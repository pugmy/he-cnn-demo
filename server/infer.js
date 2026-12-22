// 서버 쪽 암호화 추론: docs/API.md 방식(대각선 + BSGS)을 tests/he_error.mjs 참조 코드대로 옮겼어요.
// 모델 두 가지: mlp(784-128-x²-10, 예전 데모)와 cnn(합성곱 → x² → 완전연결, 기본). 둘 다 곱셈 깊이 3, 같은 암호 파라미터예요.
// 비밀키는 다루지 않아요. KeyGenerator, Decryptor를 만들지 마세요.
import fs from 'node:fs'
import SEAL from 'node-seal'
import { params as defaultParams, modelKind } from './params.js'

const mod = (a, m) => ((a % m) + m) % m
const seal = await SEAL()
export { seal } // 같은 wasm 인스턴스여야 객체를 주고받을 수 있어서 측정·테스트 코드도 이걸 써요
export const zstd = seal.ComprModeType.zstd

// 엔진 하나 = 암호 문맥 + 인코딩된 모델. 서버는 아래 기본 엔진 하나를 쓰고, experiments/의 측정 코드는 다른 가중치로 엔진을 더 만들어요.
export function createEngine(params, W) {
  const S = params.slotCount
  const scale = 2 ** params.scaleBits
  const parms = new seal.EncryptionParameters(seal.SchemeType.ckks)
  parms.setPolyModulusDegree(params.polyModulusDegree)
  parms.setCoeffModulus(seal.CoeffModulus.Create(params.polyModulusDegree, Int32Array.from(params.coeffModulusBits)))
  const context = new seal.SEALContext(parms, true, seal.SecLevelType.tc128)
  if (!context.parametersSet()) throw new Error(context.parameterErrorMessage())
  const encoder = new seal.CKKSEncoder(context)
  const ev = new seal.Evaluator(context)
  const firstId = context.firstParmsId()
  const enc = (a, parmsId) => { const p = new seal.Plaintext(); encoder.encode(a, scale, p); if (parmsId) ev.plainModSwitchToInplace(p, parmsId); return p }

  // ---------- 모델 (없으면 modelLoaded=false, 요청은 MODEL_NOT_READY) ----------
  let model = null
  try {
    model = params.model.kind === 'cnn' ? buildCnn(W) : buildMlp(W)
  } catch (e) {
    console.error('모델을 읽지 못했어요:', e.message)
  }

  function buildMlp(W) {
    const W1p = (i, j) => (j < 784 ? W.W1[i][j] : 0)
    const W2p = (i, j) => (i < 10 ? W.W2[i][j] : 0)
    // 층 1 대각선: d'_{g,b}[t] = W1p[(t-16g)%128][((t-16g)+16g+b)%1024], 입력 암호문과 같은 단계로 미리 인코딩
    const p1 = []
    for (let g = 0; g < 8; g++) { p1.push([]); for (let b = 0; b < 16; b++) {
      const k = 16 * g + b, a = new Float64Array(S)
      for (let t = 0; t < S; t++) { const tt = mod(t - 16 * g, S); a[t] = W1p(tt % 128, (tt + k) % 1024) }
      p1[g].push(enc(a, firstId)) } }
    // 층 2 대각선은 제곱 뒤 단계(parmsId)가 필요해서 요청 때 만들어요 (16개라 가벼움)
    const d2 = []
    for (let k = 0; k < 16; k++) { const a = new Float64Array(S); for (let t = 0; t < S; t++) a[t] = W2p(t % 16, (t + k) % 128); d2.push(a) }
    return {
      p1, d2,
      b1Tile: new Float64Array(S).map((_, t) => W.b1[t % 128]),
      b2Tile: new Float64Array(S).map((_, t) => (t % 16 < 10 ? W.b2[t % 16] : 0))
    }
  }

  // CNN 칸 배치: 입력 이미지는 1024칸(픽셀 y·28+x)을 4번 복사한 4096칸. 합성곱은 "슬롯 p에서 출력 위치 (y',x')의 창이 시작"되게 두어
  // (p = stride·(28y'+x')) 탭마다 입력을 ky·28+kx칸 돌려 곱하고 더하면 돼요. 채널 4개는 4096칸의 서로 다른 1024칸 블록에 담겨
  // 암호문 하나가 되고(채널을 블록별로 가르는 건 평문 가중치가 해요), 채널이 8개면 암호문 둘이에요.
  function buildCnn(W) {
    const { k, stride: s, channels: C, outSize: O, W: cw, b: cb } = W.conv
    if (C % 4 !== 0 || !(s * (28 * (O - 1) + (O - 1)) < 1024)) throw new Error('이 배치에 안 맞는 CNN이에요')
    const G = C / 4
    const pos = new Array(1024).fill(null) // 슬롯 p -> [y', x'] (유효한 출력 위치만)
    for (let y = 0; y < O; y++) for (let x = 0; x < O; x++) pos[s * (28 * y + x)] = [y, x]
    const slotInfo = (j) => { const c = Math.floor(j / 1024), p = pos[j % 1024]; return p ? [c, p[0], p[1]] : null } // [블록=채널 mod 4, y, x]
    // 합성곱 평문: 탭 (ky,kx)의 가중치 벡터를 만들고 giant step(28ky)만큼 미리 밀어서 baby 회전 뒤에 곱해요.
    const pc = []
    for (let g = 0; g < G; g++) { pc.push([]); for (let ky = 0; ky < k; ky++) { pc[g].push([]); for (let kx = 0; kx < k; kx++) {
      const a = new Float64Array(S)
      for (let j = 0; j < S; j++) { const info = slotInfo(mod(j - 28 * ky, S)); if (info) a[j] = cw[4 * g + info[0]][ky][kx] }
      pc[g][ky].push(enc(a, firstId)) } } }
    const bc = []
    for (let g = 0; g < G; g++) { const a = new Float64Array(S); for (let j = 0; j < S; j++) { const info = slotInfo(j); if (info) a[j] = cb[4 * g + info[0]] } bc.push(a) }
    // 완전연결 16 x (채널·위치) 대각선: D_{g,d}[i] = W2[i%16][특징(슬롯 (i+d)%4096)], BSGS용으로 giant(4gg)만큼 밀어요. 제곱 뒤 단계가 필요해서 요청 때 인코딩.
    const fcDiag = (t, d) => {
      const a = new Float64Array(S)
      for (let i = 0; i < S; i++) { const r = i % 16; if (r >= 10) continue; const info = slotInfo((i + d) % S); if (info) a[i] = W.W2[r][(4 * t + info[0]) * O * O + info[1] * O + info[2]] }
      return a
    }
    const fc = []
    for (let t = 0; t < G; t++) { fc.push([]); for (let gg = 0; gg < 4; gg++) { fc[t].push([]); for (let b = 0; b < 4; b++) {
      const D = fcDiag(t, 4 * gg + b), a = new Float64Array(S)
      for (let j = 0; j < S; j++) a[j] = D[mod(j - 4 * gg, S)]
      fc[t][gg].push(a) } } }
    return { cnn: true, k, G, pc, bc, fc, b2Tile: new Float64Array(S).map((_, t) => (t % 16 < 10 ? W.b2[t % 16] : 0)) }
  }

  const modelLoaded = () => model !== null

  // ---------- 키 ----------
  function loadKeys(relinB64, galoisB64) {
    const relin = new seal.RelinKeys(), galois = new seal.GaloisKeys()
    try { relin.loadFromBase64(context, relinB64); galois.loadFromBase64(context, galoisB64) } catch (e) { relin.delete(); galois.delete(); throw e }
    return { relin, galois }
  }
  function loadCiphertext(b64) {
    const ct = new seal.Ciphertext()
    try { ct.loadFromBase64(context, b64) } catch (e) { ct.delete(); throw e }
    return ct
  }

  // ---------- 추론: 입력 암호문 -> 결과 암호문(호출한 쪽이 delete) ----------
  const ops = (galois, relin) => ({
    rot: (ct, k) => { const o = new seal.Ciphertext(); ev.rotateVector(ct, k, galois, o); return o },
    addInto: (a, b) => ev.add(a, b, a),
    mulPlain: (ct, p) => { const o = new seal.Ciphertext(); ev.multiplyPlain(ct, p, o); return o },
    rescale: (ct) => { ev.rescaleToNextInplace(ct); ct.setScale(scale) },
    addTile: (ct, tile) => { const p = new seal.Plaintext(); encoder.encode(tile, ct.scale(), p); ev.plainModSwitchToInplace(p, ct.parmsId()); ev.addPlainInplace(ct, p); p.delete() },
    square: (ct) => { ev.squareInplace(ct); ev.relinearizeInplace(ct, relin) }
  })

  function inferMlp(x, { relin, galois }) {
    const { rot, addInto, mulPlain, rescale, addTile, square } = ops(galois, relin)
    // 층 1
    const baby = [x]; for (let b = 1; b < 16; b++) baby.push(rot(x, b))
    let T = null
    for (let g = 0; g < 8; g++) {
      let acc = null
      for (let b = 0; b < 16; b++) { const m = mulPlain(baby[b], model.p1[g][b]); if (!acc) acc = m; else { addInto(acc, m); m.delete() } }
      if (g > 0) { const r = rot(acc, 16 * g); acc.delete(); acc = r }
      if (!T) T = acc; else { addInto(T, acc); acc.delete() }
    }
    baby.slice(1).forEach(c => c.delete())
    rescale(T)
    for (const s of [512, 256, 128]) { const r = rot(T, s); addInto(T, r); r.delete() }
    addTile(T, model.b1Tile)
    // 제곱
    square(T); rescale(T)
    // 층 2
    const baby2 = [T]; for (let k = 1; k < 16; k++) baby2.push(rot(T, k))
    let U = null
    for (let k = 0; k < 16; k++) {
      const pl = new seal.Plaintext(); encoder.encode(model.d2[k], scale, pl); ev.plainModSwitchToInplace(pl, T.parmsId())
      const m = mulPlain(baby2[k], pl); pl.delete()
      if (!U) U = m; else { addInto(U, m); m.delete() }
    }
    baby2.forEach(c => c.delete())
    rescale(U)
    for (const s of [64, 32, 16]) { const r = rot(U, s); addInto(U, r); r.delete() }
    addTile(U, model.b2Tile)
    return U
  }

  function inferCnn(x, { relin, galois }) {
    const { rot, addInto, mulPlain, rescale, addTile, square } = ops(galois, relin)
    const { k, G } = model
    // 층 1(합성곱): baby = 입력을 kx칸 회전, 줄(ky)마다 곱해 더한 뒤 28·ky칸 회전(giant)해서 합쳐요. 곱셈 깊이 1.
    const R = [x]; for (let kx = 1; kx < k; kx++) R.push(rot(x, kx))
    const Z = []
    for (let g = 0; g < G; g++) {
      let acc = null
      for (let ky = 0; ky < k; ky++) {
        let u = null
        for (let kx = 0; kx < k; kx++) { const m = mulPlain(R[kx], model.pc[g][ky][kx]); if (!u) u = m; else { addInto(u, m); m.delete() } }
        if (ky > 0) { const r = rot(u, 28 * ky); u.delete(); u = r }
        if (!acc) acc = u; else { addInto(acc, u); u.delete() }
      }
      rescale(acc)
      addTile(acc, model.bc[g])
      square(acc); rescale(acc) // 활성화 x² (깊이 1)
      Z.push(acc)
    }
    R.slice(1).forEach(c => c.delete())
    // 층 2(완전연결 16 x 4096G): 대각선 16개를 baby 4 x giant 4로 나눠 곱하고, 마지막에 16칸 주기로 접어 더해요. 곱셈 깊이 1.
    const baby = Z.map((z) => { const b = [z]; for (let i = 1; i < 4; i++) b.push(rot(z, i)); return b })
    let U = null
    for (let gg = 0; gg < 4; gg++) {
      let v = null
      for (let t = 0; t < G; t++) for (let b = 0; b < 4; b++) {
        const pl = new seal.Plaintext(); encoder.encode(model.fc[t][gg][b], scale, pl); ev.plainModSwitchToInplace(pl, Z[0].parmsId())
        const m = mulPlain(baby[t][b], pl); pl.delete()
        if (!v) v = m; else { addInto(v, m); m.delete() }
      }
      if (gg > 0) { const r = rot(v, 4 * gg); v.delete(); v = r }
      if (!U) U = v; else { addInto(U, v); v.delete() }
    }
    baby.forEach((b) => b.forEach((c) => c.delete()))
    rescale(U)
    for (const s of [2048, 1024, 512, 256, 128, 64, 32, 16]) { const r = rot(U, s); addInto(U, r); r.delete() }
    addTile(U, model.b2Tile)
    return U
  }

  return { context, params, modelLoaded, loadKeys, loadCiphertext, infer: (x, keys) => (model.cnn ? inferCnn(x, keys) : inferMlp(x, keys)) }
}

// ---------- 기본 엔진(서버가 쓰는 모델) ----------
const weightsFile = modelKind === 'mlp' ? '../model/weights.json' : '../model/weights_cnn.json'
let W = null
try { W = JSON.parse(fs.readFileSync(new URL(weightsFile, import.meta.url))) } catch (e) { console.error('가중치 파일을 읽지 못했어요:', weightsFile, e.message) }
const engine = createEngine(defaultParams, W)
export const { context, modelLoaded, loadKeys, loadCiphertext, infer } = engine
