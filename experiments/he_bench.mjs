// 암호화 추론 벤치: tests/he_error.mjs(대각선 + BSGS)를 활성화 함수와 CKKS 파라미터를 바꿀 수 있게 일반화.
// 사용법: node he_bench.mjs --model poly3 --n 8192 --bits 40,30,30,30,30,40 --scale 30 --images 300 --out results/exp1.jsonl
// 이 파일은 실험용이라 KeyGenerator/Decryptor를 쓴다(서버 코드와 무관).
import SEAL from 'node-seal'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const here = path.dirname(fileURLToPath(import.meta.url))
const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d }
const MODEL = arg('model', 'square')
const N = +arg('n', 8192)
const BITS = arg('bits', '50,35,35,35,60').split(',').map(Number)
const SCALE_BITS = +arg('scale', 35)
const IMAGES = +arg('images', 20)
const OUT = arg('out', null)
const LABEL = arg('label', '')
const TEST = arg('test', 'test.json') // models/ 안의 평가 이미지 파일
const scale = 2 ** SCALE_BITS
const S = N / 2
const STEPS = [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,32,48,64,80,96,112,128,256,512]

const record = { label: LABEL, model: MODEL, polyModulusDegree: N, coeffModulusBits: BITS, bitsTotal: BITS.reduce((a, b) => a + b, 0), scaleBits: SCALE_BITS, images: IMAGES }
const finish = (extra) => {
  Object.assign(record, extra)
  console.log(JSON.stringify(record, null, 2))
  if (OUT) { fs.mkdirSync(path.dirname(path.resolve(here, OUT)), { recursive: true }); fs.appendFileSync(path.resolve(here, OUT), JSON.stringify(record) + '\n') }
  process.exit(0)
}

const W = JSON.parse(fs.readFileSync(path.join(here, 'models', MODEL + '.json')))
const test = JSON.parse(fs.readFileSync(path.join(here, 'models', TEST)))
const coef = W.act.coef
const deg = coef.length - 1

// ---------- SEAL 준비 ----------
const seal = await SEAL()
const parms = new seal.EncryptionParameters(seal.SchemeType.ckks)
parms.setPolyModulusDegree(N)
let context
try {
  parms.setCoeffModulus(seal.CoeffModulus.Create(N, Int32Array.from(BITS)))
  context = new seal.SEALContext(parms, true, seal.SecLevelType.tc128)
  if (!context.parametersSet()) finish({ status: 'rejected', reason: context.parameterErrorMessage() })
} catch (e) { finish({ status: 'rejected', reason: String(e?.message ?? e) }) }
const levels = BITS.length - 2 // rescale로 쓸 수 있는 단계 수
record.rescaleLevels = levels

const zstd = seal.ComprModeType.zstd
const keygen = new seal.KeyGenerator(context)
const sk = keygen.secretKey()
const encoder = new seal.CKKSEncoder(context)
const encryptor = new seal.Encryptor(context, keygen.createPublicKey(), sk)
const decryptor = new seal.Decryptor(context, sk)
const ev = new seal.Evaluator(context)
let t = performance.now()
const relin = keygen.createRelinKeys()
const galois = keygen.createGaloisKeysWithSteps(Int32Array.from(STEPS))
record.keygenMs = Math.round(performance.now() - t)
record.relinKeyBytesB64 = keygen.createRelinKeysSerializable().saveToBase64(zstd).length
record.galoisKeyBytesB64 = keygen.createGaloisKeysSerializableWithSteps(Int32Array.from(STEPS)).saveToBase64(zstd).length
const mod = (a, m) => ((a % m) + m) % m

// ---------- 헬퍼 ----------
const chain = (ct) => context.getContextData(ct.parmsId()).chainIndex()
const rot = (ct, k) => { const o = new seal.Ciphertext(); ev.rotateVector(ct, k, galois, o); return o }
const addInto = (a, b) => ev.add(a, b, a)
const enc = (arr, parmsId) => { const p = new seal.Plaintext(); encoder.encode(Float64Array.from(arr), scale, p); if (parmsId) ev.plainModSwitchToInplace(p, parmsId); return p }
const mulPlain = (ct, p) => { const o = new seal.Ciphertext(); ev.multiplyPlain(ct, p, o); return o }
const rescale = (ct) => { ev.rescaleToNextInplace(ct); ct.setScale(scale) }
const constVec = (c) => new Float64Array(S).fill(c)
const mulConst = (ct, c) => { const p = new seal.Plaintext(); encoder.encode(constVec(c), scale, p); ev.plainModSwitchToInplace(p, ct.parmsId()); const o = mulPlain(ct, p); p.delete(); rescale(o); return o }
const addConst = (ct, c) => { const p = new seal.Plaintext(); encoder.encode(constVec(c), ct.scale(), p); ev.plainModSwitchToInplace(p, ct.parmsId()); ev.addPlainInplace(ct, p); p.delete() }
const toLevel = (ct, ref) => { if (chain(ct) > chain(ref)) ev.cipherModSwitchToInplace(ct, ref.parmsId()); return ct } // ct를 ref 단계까지 내림
const mulCt = (a, b) => { // 단계가 다르면 높은 쪽을 내리고 곱 -> relin -> rescale
  if (chain(a) > chain(b)) toLevel(a, b); else if (chain(b) > chain(a)) toLevel(b, a)
  const o = new seal.Ciphertext(); ev.multiply(a, b, o); ev.relinearizeInplace(o, relin); rescale(o); return o
}
const sqr = (a) => { const o = new seal.Ciphertext(); ev.square(a, o); ev.relinearizeInplace(o, relin); rescale(o); return o }
const sumAligned = (list) => { // 가장 낮은 단계에 맞춰 모두 더함
  const low = list.reduce((m, c) => (chain(c) < chain(m) ? c : m))
  for (const c of list) if (c !== low) toLevel(c, low)
  const acc = list[0]; for (let i = 1; i < list.length; i++) { addInto(acc, list[i]); list[i].delete() }
  return acc
}

// 활성화 p(x): 0이 아닌 계수만 쓴다(대칭 구간 근사는 홀수 계수가 0). 곱셈 깊이는 아래 계획에서 정해진다.
//  - 실제 차수 2: p = c2 (x+h)^2 + k 로 바꿔 (x+h)^2 만 암호문에서 계산(깊이 1). c2와 k는 층 2의 W2, b2에 접어 넣는다.
//  - 그 밖: x^2(깊이1), x^4(깊이2), 항마다 (c5 x + c4)·x^4, (c3 x + c2)·x^2, c1 x 로 묶어 계산해 깊이를 최소로 한다.
const NZ = 1e-9
const nz = (c) => Math.abs(c) > NZ
let effDeg = 0; coef.forEach((c, i) => { if (nz(c)) effDeg = i })
const [c0, c1, c2, c3 = 0, c4 = 0, c5 = 0] = coef.map((c) => (nz(c) ? c : 0))
const foldQuad = effDeg === 2
const shiftH = foldQuad ? c1 / (2 * c2) : 0
const w2Scale = foldQuad ? c2 : 1
const w2Bias = foldQuad ? c0 - (c1 * c1) / (4 * c2) : 0 // W2 행합 * w2Bias 가 b2에 더해진다
const actDepth = foldQuad ? 1 : (c4 || c5) ? 3 : (c3 ? 2 : (c2 ? 2 : 1))
record.activationDegree = effDeg
record.fittedDegree = deg
record.activationDepth = actDepth
record.multiplicativeDepth = 1 + actDepth + 1
record.foldedIntoNextLayer = foldQuad
if (levels < record.multiplicativeDepth) finish({ status: 'too_shallow', reason: `곱셈 깊이 ${record.multiplicativeDepth} > 가능한 rescale ${levels}` })

function activation(x) {
  if (foldQuad) { if (shiftH !== 0) addConst(x, shiftH); return sqr(x) }
  const terms = []
  let x2 = null, x4 = null
  if (c2 || c3 || c4 || c5) x2 = sqr(x)
  if (c4 || c5) x4 = sqr(x2)
  if (c5) { const a = mulConst(x, c5); if (c4) addConst(a, c4); terms.push(mulCt(a, x4)); a.delete() }
  else if (c4) terms.push(mulConst(x4, c4))
  if (c3) { const a = mulConst(x, c3); if (c2) addConst(a, c2); terms.push(mulCt(a, x2)); a.delete() }
  else if (c2) terms.push(mulConst(x2, c2))
  if (c1) terms.push(mulConst(x, c1))
  x2?.delete(); x4?.delete()
  const out = sumAligned(terms)
  addConst(out, c0)
  return out
}

// ---------- 대각선 평문 (층 1은 입력 단계, 층 2는 활성화 뒤 단계) ----------
const W1p = (i, j) => (j < 784 ? W.W1[i][j] : 0)
const W2p = (i, j) => (i < 10 ? W.W2[i][j] * w2Scale : 0)
const probe = new seal.Ciphertext(); encryptor.encryptSymmetric(enc(new Float64Array(S)), probe)
const p1 = []
for (let g = 0; g < 8; g++) { p1.push([]); for (let b = 0; b < 16; b++) {
  const k = 16 * g + b, a = new Float64Array(S)
  for (let tt = 0; tt < S; tt++) { const q = mod(tt - 16 * g, S); a[tt] = W1p(q % 128, (q + k) % 1024) }
  p1[g].push(enc(a, probe.parmsId())) } }
const b1Tile = new Float64Array(S).map((_, i) => W.b1[i % 128])
const d2 = []
for (let k = 0; k < 16; k++) { const a = new Float64Array(S); for (let i = 0; i < S; i++) a[i] = W2p(i % 16, (i + k) % 128); d2.push(a) }
const rowSum = (r) => W.W2[r].reduce((p, q) => p + q, 0)
const b2Tile = new Float64Array(S).map((_, i) => (i % 16 < 10 ? W.b2[i % 16] + w2Bias * rowSum(i % 16) : 0))
const addTile = (ct, tile) => { const p = new seal.Plaintext(); encoder.encode(tile, ct.scale(), p); ev.plainModSwitchToInplace(p, ct.parmsId()); ev.addPlainInplace(ct, p); p.delete() }

function encryptedInfer(pixels) {
  const slots = new Float64Array(S).map((_, k) => (k % 1024 < 784 ? pixels[k % 1024] : 0))
  const x = new seal.Ciphertext(); let inB64; { const sp = enc(slots); encryptor.encryptSymmetric(sp, x); const sc = encryptor.encryptSymmetricSerializable(sp); inB64 = sc.saveToBase64(zstd).length; sc.delete(); sp.delete() } // 크기는 브라우저가 보내는 직렬화 방식(seed 포함)으로 잼
  const t0 = performance.now()
  const baby = [x]; for (let b = 1; b < 16; b++) baby.push(rot(x, b))
  let T = null
  for (let g = 0; g < 8; g++) {
    let acc = null
    for (let b = 0; b < 16; b++) { const m = mulPlain(baby[b], p1[g][b]); if (!acc) acc = m; else { addInto(acc, m); m.delete() } }
    if (g > 0) { const r = rot(acc, 16 * g); acc.delete(); acc = r }
    if (!T) T = acc; else { addInto(T, acc); acc.delete() }
  }
  baby.slice(1).forEach(c => c.delete())
  rescale(T)
  for (const s of [512, 256, 128]) { const r = rot(T, s); addInto(T, r); r.delete() }
  addTile(T, b1Tile)
  const H = activation(T); T.delete()
  const baby2 = [H]; for (let k = 1; k < 16; k++) baby2.push(rot(H, k))
  let U = null
  for (let k = 0; k < 16; k++) { const pl = enc(d2[k], H.parmsId()); const m = mulPlain(baby2[k], pl); pl.delete(); if (!U) U = m; else { addInto(U, m); m.delete() } }
  baby2.forEach(c => c.delete())
  rescale(U)
  for (const s of [64, 32, 16]) { const r = rot(U, s); addInto(U, r); r.delete() }
  addTile(U, b2Tile)
  const ms = performance.now() - t0
  const outB64 = U.saveToBase64(zstd).length
  const out = new seal.Plaintext(); decryptor.decrypt(U, out)
  const logits = Array.from(encoder.decodeFloat64(out)).slice(0, 10)
  out.delete(); U.delete(); x.delete()
  return { logits, ms, inB64, outB64 }
}

// ---------- 평문 기준 (float64, 같은 가중치·같은 다항식) ----------
const act = (z) => { let y = 0; for (let i = coef.length - 1; i >= 0; i--) y = y * z + coef[i]; return y }
function plainLogits(x) {
  const h = W.W1.map((row, i) => { let s = W.b1[i]; for (let j = 0; j < 784; j++) s += row[j] * x[j]; return act(s) })
  return W.W2.map((row, i) => { let s = W.b2[i]; for (let j = 0; j < 128; j++) s += row[j] * h[j]; return s })
}

// ---------- 실행 ----------
const argmax = (a) => a.indexOf(Math.max(...a))
let maxErr = 0, sumErr = 0, agree = 0, encOk = 0, plainOk = 0, totMs = 0, inB = 0, outB = 0
const msList = [], errList = []
try {
  for (let i = 0; i < IMAGES; i++) {
    const px = test.pixels[i], label = test.labels[i]
    const ref = plainLogits(px), r = encryptedInfer(px)
    const err = Math.max(...ref.map((v, k) => Math.abs(v - r.logits[k])))
    maxErr = Math.max(maxErr, err); sumErr += err; totMs += r.ms; msList.push(r.ms); errList.push(err); inB = r.inB64; outB = r.outB64
    if (argmax(ref) === argmax(r.logits)) agree++
    if (argmax(r.logits) === label) encOk++
    if (argmax(ref) === label) plainOk++
    if (i % 50 === 49) console.error(`... ${i + 1}/${IMAGES}`)
  }
} catch (e) { finish({ status: 'error', reason: String(e?.message ?? e), partial: { done: encOk } }) }
const n = IMAGES
const mean = (a) => a.reduce((p, q) => p + q, 0) / a.length
const std = (a) => { const m = mean(a); return Math.sqrt(a.reduce((p, q) => p + (q - m) ** 2, 0) / Math.max(1, a.length - 1)) }
const warm = msList.length > 5 ? msList.slice(1) : msList // 첫 이미지는 wasm 예열이라 시간 통계에서 뺀다
finish({
  status: 'ok', maxLogitError: maxErr, meanMaxLogitError: sumErr / n,
  predictionAgree: agree / n, plainAccuracyOnSubset: plainOk / n, encAccuracyOnSubset: encOk / n,
  meanComputeMs: Math.round(mean(warm)), meanComputeMsExact: mean(warm), stdComputeMs: std(warm), stdMaxLogitError: std(errList), inputCiphertextBytesB64: inB, outputCiphertextBytesB64: outB
})
