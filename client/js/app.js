// 화면 흐름: 설정 받기 → 키 만들기 → 키 올리기(세션) → [그리기 → 암호화 → 추론 → 복호화]
// api.js는 USE_MOCK = false로 실제 서버를, he.js는 브라우저용 node-seal(/vendor/node-seal)로 암호화·복호화한다. 둘을 고치면 API.md도 같이 맞춘다.
import { getParams, openSession, infer } from './api.js'
import { createKeys, encryptImage, decryptLogits } from './he.js'
import { createGrid } from './grid.js'

const $ = (id) => document.getElementById(id)

const state = {
  params: null,
  weights: null, // 평문 비교용 model/weights.json
  sessionId: null,
  keys: null, // { relinKeys, galoisKeys } 처음 만든 평가키. 세션 만료 시 그대로 다시 올린다
  keygenMs: null,
  keyBytes: 0,
  ready: false,
  busy: false
}

// ---------- 작은 도우미 ----------
function fmtBytes(n) {
  if (n == null || Number.isNaN(n)) return '—'
  if (n < 1024) return `${n}B`
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(n < 10240 ? 1 : 0)}KB`
  return `${(n / 1024 / 1024).toFixed(1)}MB`
}
const fmtMs = (ms) => (ms == null ? '—' : ms >= 1000 ? `${(ms / 1000).toFixed(2)}초` : `${Math.round(ms)}ms`)
const now = () => performance.now()

// mock처럼 순식간에 끝나는 단계도 문구가 눈에 보이도록 최소 표시 시간을 둔다.
// 걸린 시간 측정은 이 대기와 별개로 실제 작업 시간만 잰다.
const MIN_PHASE_MS = 400
async function timed(fn) {
  const t0 = now()
  const value = await fn()
  const ms = now() - t0
  if (ms < MIN_PHASE_MS) await new Promise((r) => setTimeout(r, MIN_PHASE_MS - ms))
  return { value, ms }
}

function setStatus(kind, text) {
  $('status').dataset.state = kind
  $('status-text').textContent = text
}

function setStep(name, stepState, time) {
  const li = document.querySelector(`#steps li[data-step="${name}"]`)
  if (stepState) li.dataset.state = stepState
  else delete li.dataset.state
  li.querySelector('.t').textContent = time ?? ''
}
function resetSteps() {
  for (const s of ['encrypt', 'send', 'compute', 'decrypt']) setStep(s, null)
}

function showError(err) {
  const box = $('error')
  if (!err) { box.hidden = true; box.textContent = ''; return }
  box.hidden = false
  box.textContent = err.message || String(err) // 서버가 준 message를 그대로 보여 준다
}

// 추론 중에는 버튼 글자로 지금 단계를 보여 준다
const BTN_IDLE = '암호화해서 예측하기'
function setPhase(text) {
  $('btn-predict').textContent = text ?? BTN_IDLE
  $('predict-hint').textContent = text ? '잠시만 기다려 주세요.' : ''
}

function softmax(xs) {
  const m = Math.max(...xs)
  const e = xs.map((x) => Math.exp(x - m))
  const s = e.reduce((a, b) => a + b, 0)
  return e.map((x) => x / s)
}

// ---------- 입력 칸 ----------
const grid = createGrid($('grid'), { onChange: updatePredictButton })

$('mode-draw').addEventListener('click', () => {
  grid.setMode('draw')
  $('mode-draw').classList.add('on'); $('mode-erase').classList.remove('on')
})
$('mode-erase').addEventListener('click', () => {
  grid.setMode('erase')
  $('mode-erase').classList.add('on'); $('mode-draw').classList.remove('on')
})
$('btn-clear').addEventListener('click', () => grid.clear())
$('btn-predict').addEventListener('click', predict)

function updatePredictButton() {
  const btn = $('btn-predict')
  const hint = $('predict-hint')
  if (state.busy) { btn.disabled = true; return }
  if (!state.ready) { btn.disabled = true; hint.textContent = '키를 준비하는 중이에요.'; return }
  if (grid.isEmpty()) { btn.disabled = true; hint.textContent = '위 칸에 0~9 숫자 하나를 그려 주세요.'; return }
  btn.disabled = false
  hint.textContent = '그림은 암호화된 뒤에만 서버로 가요.'
}

// ---------- 결과 그리기 ----------
function renderBars(probs, logits) {
  const labels = state.params?.output.labels ?? probs.map((_, i) => String(i))
  const top = probs ? probs.indexOf(Math.max(...probs)) : -1
  $('bars').innerHTML = labels.map((lab, i) => {
    const p = probs ? probs[i] : 0
    const l = logits ? logits[i] : null
    return `<div class="bar${i === top ? ' best' : ''}">
      <span class="lab">${lab}</span>
      <span class="track"><span class="fill" style="width:${(p * 100).toFixed(1)}%"></span></span>
      <span class="val">${probs ? (p * 100).toFixed(1) + '%' : '—'}${l != null ? `<span class="logit">${l.toFixed(2)}</span>` : ''}</span>
    </div>`
  }).join('')
}

function renderResult(logits) {
  const probs = softmax(logits)
  const top = probs.indexOf(Math.max(...probs))
  const label = state.params.output.labels[top]
  $('pred').textContent = label
  $('pred').classList.remove('empty')
  $('pred-conf').textContent = `${label} · 확률 ${(probs[top] * 100).toFixed(1)}%`
  renderBars(probs, logits)
}

// 같은 그림을 브라우저에서 평문으로도 계산해 암호문 결과와 비교한다 (입력은 0~1 그대로).
// 가중치 파일에 type이 'cnn'이면 합성곱 → x² → 완전연결, 아니면 예전 784-128-x²-10이다. server/plain.js와 같은 계산이다.
function plainLogits(W, x) {
  let feats
  if (W.type === 'cnn') {
    const { k, stride: s, channels: C, outSize: O, W: cw, b } = W.conv
    feats = []
    for (let c = 0; c < C; c++) for (let y = 0; y < O; y++) for (let xx = 0; xx < O; xx++) {
      let z = b[c]
      for (let ky = 0; ky < k; ky++) for (let kx = 0; kx < k; kx++) z += cw[c][ky][kx] * x[(s * y + ky) * 28 + s * xx + kx]
      feats.push(z * z)
    }
  } else {
    feats = W.W1.map((row, i) => { let z = W.b1[i]; for (let j = 0; j < row.length; j++) z += row[j] * x[j]; return z * z })
  }
  return W.W2.map((row, i) => { let z = W.b2[i]; for (let j = 0; j < row.length; j++) z += row[j] * feats[j]; return z })
}

function renderPlainCompare(pixels, logits) {
  if (!state.weights) return
  const t0 = now()
  const ref = plainLogits(state.weights, pixels)
  const ms = now() - t0
  const argmax = (a) => a.indexOf(Math.max(...a))
  const err = Math.max(...ref.map((v, i) => Math.abs(v - logits[i])))
  const same = argmax(ref) === argmax(logits)
  $('plain-pred').textContent = `${state.params.output.labels[argmax(ref)]} (암호문 결과와 ${same ? '같아요' : '달라요'})`
  $('plain-err').textContent = err.toExponential(2)
  $('plain-ms').textContent = fmtMs(ms)
  $('plain-cmp').hidden = false
}

function renderParams(p) {
  const rows = [
    ['모델', `${p.model.name} (${p.model.layers.join(' → ')})`],
    ['스킴', `${p.scheme.toUpperCase()} · ${p.securityLevel}비트 보안`],
    ['polyModulusDegree', `${p.polyModulusDegree} (칸 ${p.slotCount}개)`],
    ['coeffModulus', `[${p.coeffModulusBits.join(', ')}]비트 · scale 2^${p.scaleBits}`],
    ['입력 배치', `${p.input.length}칸 → ${p.input.paddedLength}칸 × ${p.input.replicas}번 복사`],
    ['회전 키', `${p.galoisSteps.length}개`],
    ['평문 정확도', p.model.plaintextAccuracy != null ? `${(p.model.plaintextAccuracy * 100).toFixed(1)}%` : '아직 없음']
  ]
  $('params').innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('')
}

// ---------- 준비: 설정 → 키 → 세션 ----------
async function loadParams() {
  setStatus('loading', '서버 설정 받는 중…')
  state.params = await getParams()
  renderParams(state.params)
  $('compute-desc').textContent = state.params.model.layers.join(' → ')
  // 평문 비교용 가중치. 못 받으면 비교만 건너뛴다.
  fetch('/model/weights.json').then((r) => r.json()).then((w) => { state.weights = w }).catch((e) => console.warn('평문 비교 꺼짐:', e))
  renderBars(null, null)
}

// 키를 새로 만든다. 비밀키가 바뀌므로 INVALID_KEYS처럼 파라미터가 달라졌을 때만 부른다.
async function makeKeys() {
  setStatus('loading', '키 만드는 중…')
  const { value: keys, ms } = await timed(() => createKeys(state.params))
  state.keys = keys
  state.keygenMs = ms
  state.keyBytes = keys.relinKeys.length + keys.galoisKeys.length
}

// 이미 만든 키(state.keys)를 서버에 올리고 세션을 연다. 세션이 만료됐을 때는 이것만 다시 부른다.
async function uploadKeys(label = '키 업로드 중…') {
  const { keys } = state
  setStatus('loading', `${label} (${fmtBytes(state.keyBytes)})`)
  const t1 = now()
  const session = await openSession(keys.relinKeys, keys.galoisKeys)
  const uploadMs = now() - t1

  state.sessionId = session.sessionId
  $('c-keys').textContent = fmtBytes(state.keyBytes)
  $('c-loadkeys').textContent = fmtMs(session.timingMs?.loadKeys)
  $('cost-detail').textContent =
    `키 생성 ${fmtMs(state.keygenMs)} · 키 업로드 ${fmtMs(uploadMs)} · ` +
    `relin ${fmtBytes(keys.relinKeys.length)} + Galois ${fmtBytes(keys.galoisKeys.length)}`
  setStatus('ready', '준비됨 · 비밀키는 이 브라우저에만 있어요')
}

async function setupSession() {
  state.ready = false
  updatePredictButton()
  await makeKeys()
  await uploadKeys()
  state.ready = true
  updatePredictButton()
}

async function boot() {
  try {
    await loadParams()
    await setupSession()
  } catch (err) {
    console.error(err)
    setStatus('error', '준비 실패')
    showError(err)
  }
}

// ---------- 예측 ----------
async function inferWithRecovery(ciphertext) {
  try {
    return await infer(state.sessionId, ciphertext)
  } catch (err) {
    // 세션 만료: 같은 키를 다시 올리고 한 번만 재시도.
    // 키를 새로 만들면 이 암호문(옛 비밀키로 암호화)을 새 비밀키로 풀게 되므로 절대 새로 만들지 않는다.
    if (err.code === 'SESSION_NOT_FOUND') {
      await uploadKeys('세션이 만료돼 키 다시 올리는 중…')
      return infer(state.sessionId, ciphertext)
    }
    throw err
  }
}

async function predict() {
  if (state.busy || !state.ready || grid.isEmpty()) return
  state.busy = true
  grid.setLocked(true)
  updatePredictButton()
  showError(null)
  resetSteps()
  let current = 'encrypt'

  try {
    const pixels = grid.getPixels()

    // 1) 암호화
    setPhase('암호화 중…')
    setStep('encrypt', 'active')
    const { value: ciphertext, ms: encMs } = await timed(() => encryptImage(pixels))
    setStep('encrypt', 'done', fmtMs(encMs))

    // 2~3) 전송 + 서버 계산
    current = 'send'
    setPhase('서버 계산 중…')
    setStep('send', 'active')
    setStep('compute', 'active')
    const t1 = now()
    const res = await inferWithRecovery(ciphertext)
    const roundTrip = now() - t1
    const serverMs = res.timingMs?.total ?? 0
    setStep('send', 'done', fmtMs(Math.max(0, roundTrip - serverMs)))
    setStep('compute', 'done', fmtMs(res.timingMs?.compute))

    // 4) 복호화
    current = 'decrypt'
    setPhase('복호화 중…')
    setStep('decrypt', 'active')
    const { value: all, ms: decMs } = await timed(() => decryptLogits(res.ciphertext))
    const logits = Array.from(all).slice(0, res.outputLength ?? state.params.output.length)
    setStep('decrypt', 'done', fmtMs(decMs))

    const totalMs = encMs + roundTrip + decMs // 최소 표시 대기는 빼고 실제 작업 시간만
    renderResult(logits)
    renderPlainCompare(pixels, logits)

    // 서버가 본 것
    $('seen-in').textContent = ciphertext.slice(0, 40) + '…'
    $('seen-in-size').textContent = fmtBytes(res.bytes?.request ?? ciphertext.length)
    $('seen-out').textContent = res.ciphertext.slice(0, 40) + '…'
    $('seen-out-size').textContent = fmtBytes(res.bytes?.response ?? res.ciphertext.length)

    // 비용
    $('c-req').textContent = fmtBytes(res.bytes?.request)
    $('c-res').textContent = fmtBytes(res.bytes?.response)
    $('c-compute').textContent = fmtMs(res.timingMs?.compute)
    $('c-total').textContent = fmtMs(totalMs)
    const t = res.timingMs ?? {}
    $('cost-timing').textContent =
      `서버 timingMs: 읽기 ${fmtMs(t.load)} · 계산 ${fmtMs(t.compute)} · 합계 ${fmtMs(t.total)} / ` +
      `bytes: 요청 ${(res.bytes?.request ?? 0).toLocaleString()}B · 응답 ${(res.bytes?.response ?? 0).toLocaleString()}B`
  } catch (err) {
    console.error(err)
    setStep(current, 'error')
    if (current === 'send') setStep('compute', null)
    showError(err)
    if (err.code === 'INVALID_KEYS') {
      // 파라미터가 바뀌었을 수 있음: 설정부터 다시 받고 키 재생성.
      // boot()는 기다리지 않으므로 그 전에 막아 두어야 설정을 다시 받는 동안 버튼이 눌리지 않는다.
      state.ready = false
      boot()
    }
  } finally {
    state.busy = false
    setPhase(null)
    grid.setLocked(false)
    updatePredictButton()
  }
}

boot()
