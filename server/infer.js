// 서버 쪽 암호화 추론: docs/API.md 방식(대각선 + BSGS)을 tests/he_error.mjs 참조 코드대로 옮겼어요.
// 비밀키는 다루지 않아요. KeyGenerator, Decryptor를 만들지 마세요.
import fs from 'node:fs'
import SEAL from 'node-seal'
import { params } from './params.js'

const S = params.slotCount
const scale = 2 ** params.scaleBits
const mod = (a, m) => ((a % m) + m) % m

const seal = await SEAL()
const parms = new seal.EncryptionParameters(seal.SchemeType.ckks)
parms.setPolyModulusDegree(params.polyModulusDegree)
parms.setCoeffModulus(seal.CoeffModulus.Create(params.polyModulusDegree, Int32Array.from(params.coeffModulusBits)))
export const context = new seal.SEALContext(parms, true, seal.SecLevelType.tc128)
if (!context.parametersSet()) throw new Error(context.parameterErrorMessage())
const encoder = new seal.CKKSEncoder(context)
const ev = new seal.Evaluator(context)
export const zstd = seal.ComprModeType.zstd

// ---------- 모델 (없으면 modelLoaded=false, 요청은 MODEL_NOT_READY) ----------
let model = null
try {
  const W = JSON.parse(fs.readFileSync(new URL('../model/weights.json', import.meta.url)))
  const W1p = (i, j) => (j < 784 ? W.W1[i][j] : 0)
  const W2p = (i, j) => (i < 10 ? W.W2[i][j] : 0)
  const firstId = context.firstParmsId()
  const enc = (a, parmsId) => { const p = new seal.Plaintext(); encoder.encode(a, scale, p); if (parmsId) ev.plainModSwitchToInplace(p, parmsId); return p }
  // 층 1 대각선: d'_{g,b}[t] = W1p[(t-16g)%128][((t-16g)+16g+b)%1024], 입력 암호문과 같은 단계로 미리 인코딩
  const p1 = []
  for (let g = 0; g < 8; g++) { p1.push([]); for (let b = 0; b < 16; b++) {
    const k = 16 * g + b, a = new Float64Array(S)
    for (let t = 0; t < S; t++) { const tt = mod(t - 16 * g, S); a[t] = W1p(tt % 128, (tt + k) % 1024) }
    p1[g].push(enc(a, firstId)) } }
  // 층 2 대각선은 제곱 뒤 단계(parmsId)가 필요해서 요청 때 만들어요 (16개라 가벼움)
  const d2 = []
  for (let k = 0; k < 16; k++) { const a = new Float64Array(S); for (let t = 0; t < S; t++) a[t] = W2p(t % 16, (t + k) % 128); d2.push(a) }
  model = {
    p1, d2,
    b1Tile: new Float64Array(S).map((_, t) => W.b1[t % 128]),
    b2Tile: new Float64Array(S).map((_, t) => (t % 16 < 10 ? W.b2[t % 16] : 0))
  }
} catch (e) {
  console.error('모델을 읽지 못했어요:', e.message)
}
export const modelLoaded = () => model !== null

// ---------- 키 ----------
export function loadKeys(relinB64, galoisB64) {
  const relin = new seal.RelinKeys(), galois = new seal.GaloisKeys()
  try { relin.loadFromBase64(context, relinB64); galois.loadFromBase64(context, galoisB64) } catch (e) { relin.delete(); galois.delete(); throw e }
  return { relin, galois }
}
export function loadCiphertext(b64) {
  const ct = new seal.Ciphertext()
  try { ct.loadFromBase64(context, b64) } catch (e) { ct.delete(); throw e }
  return ct
}

// ---------- 추론: 입력 암호문 -> 결과 암호문(호출한 쪽이 delete) ----------
export function infer(x, { relin, galois }) {
  const rot = (ct, k) => { const o = new seal.Ciphertext(); ev.rotateVector(ct, k, galois, o); return o }
  const addInto = (a, b) => ev.add(a, b, a)
  const mulPlain = (ct, p) => { const o = new seal.Ciphertext(); ev.multiplyPlain(ct, p, o); return o }
  const rescale = (ct) => { ev.rescaleToNextInplace(ct); ct.setScale(scale) }
  const addTile = (ct, tile) => { const p = new seal.Plaintext(); encoder.encode(tile, ct.scale(), p); ev.plainModSwitchToInplace(p, ct.parmsId()); ev.addPlainInplace(ct, p); p.delete() }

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
  ev.squareInplace(T); ev.relinearizeInplace(T, relin); rescale(T)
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
