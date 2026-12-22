// 암호화 추론 오차 측정: docs/API.md 방식(대각선 + BSGS, 4096칸)을 그대로 구현한 참조 코드.
// 실제 model/weights.json 으로 암호화 추론한 logits 를 평문 계산(float64)과 비교한다.
//
// 사용법 (tests 폴더에서):
//   npm install
//   node he_error.mjs                           # samples.json 20장, 기본 파라미터
//   node he_error.mjs --mnist DIR --start 0 --count 200   # MNIST 테스트셋(gz 4개 폴더) 추가 측정
//   node he_error.mjs --n 16384 --bits 60,40,40,40,60 --scale 40   # 다른 파라미터 후보
import SEAL from 'node-seal'
import fs from 'node:fs'
import zlib from 'node:zlib'
import { fileURLToPath } from 'node:url'
import path from 'node:path'

const here = path.dirname(fileURLToPath(import.meta.url))
const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d }
const N = +arg('n', 8192)
const BITS = arg('bits', '50,35,35,35,60').split(',').map(Number)
const SCALE_BITS = +arg('scale', 35)
const MNIST = arg('mnist', null)
const START = +arg('start', 0)
const COUNT = +arg('count', 0)       // MNIST 에서 추가로 잴 장수 (0이면 samples.json 만)
const scale = 2 ** SCALE_BITS

const W = JSON.parse(fs.readFileSync(path.join(here, '../model/weights.json')))
const samples = JSON.parse(fs.readFileSync(path.join(here, 'samples.json')))

// ---------- 평문 기준 (float64) ----------
function plainLogits(x) {
  const h = W.W1.map((row, i) => { let s = W.b1[i]; for (let j = 0; j < 784; j++) s += row[j] * x[j]; return s * s })
  return W.W2.map((row, i) => { let s = W.b2[i]; for (let j = 0; j < 128; j++) s += row[j] * h[j]; return s })
}

// ---------- SEAL 준비 ----------
const seal = await SEAL()
const parms = new seal.EncryptionParameters(seal.SchemeType.ckks)
parms.setPolyModulusDegree(N)
parms.setCoeffModulus(seal.CoeffModulus.Create(N, Int32Array.from(BITS)))
const context = new seal.SEALContext(parms, true, seal.SecLevelType.tc128)
if (!context.parametersSet()) throw new Error(context.parameterErrorMessage())
const S = N / 2
const keygen = new seal.KeyGenerator(context)
const sk = keygen.secretKey(), pk = keygen.createPublicKey(), relin = keygen.createRelinKeys()
const STEPS = [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,32,48,64,80,96,112,128,256,512] // API.md galoisSteps
const galois = keygen.createGaloisKeysWithSteps(Int32Array.from(STEPS))
const encoder = new seal.CKKSEncoder(context)
const encryptor = new seal.Encryptor(context, pk, sk)
const decryptor = new seal.Decryptor(context, sk)
const ev = new seal.Evaluator(context)
const mod = (a, m) => ((a % m) + m) % m

const rot = (ct, k) => { const o = new seal.Ciphertext(); ev.rotateVector(ct, k, galois, o); return o }
const addInto = (a, b) => ev.add(a, b, a)
const enc = (arr, parmsId) => { const p = new seal.Plaintext(); encoder.encode(Float64Array.from(arr), scale, p); if (parmsId) ev.plainModSwitchToInplace(p, parmsId); return p }
const mulPlain = (ct, p) => { const o = new seal.Ciphertext(); ev.multiplyPlain(ct, p, o); return o }
const rescale = (ct) => { ev.rescaleToNextInplace(ct); ct.setScale(scale) }

// ---------- 대각선 평문 미리 만들기 ----------
const W1p = (i, j) => (j < 784 ? W.W1[i][j] : 0)
const W2p = (i, j) => (i < 10 ? W.W2[i][j] : 0)
// 층 1: d_k[t] = W1p[t%128][(t+k)%1024],  BSGS: d'_{g,b}[t] = d_{16g+b}[t-16g]
const d1 = [] // d1[g][b] = Float64Array(S)
for (let g = 0; g < 8; g++) { d1.push([]); for (let b = 0; b < 16; b++) {
  const k = 16 * g + b, a = new Float64Array(S)
  for (let t = 0; t < S; t++) { const tt = mod(t - 16 * g, S); a[t] = W1p(tt % 128, (tt + k) % 1024) }
  d1[g].push(a) } }
const b1Tile = new Float64Array(S).map((_, t) => W.b1[t % 128])
// 층 2: d_k[t] = W2p[t%16][(t+k)%128], k = 0..15
const d2 = []
for (let k = 0; k < 16; k++) { const a = new Float64Array(S); for (let t = 0; t < S; t++) a[t] = W2p(t % 16, (t + k) % 128); d2.push(a) }
const b2Tile = new Float64Array(S).map((_, t) => (t % 16 < 10 ? W.b2[t % 16] : 0))

// 평문 미리 인코딩 (층 1: 입력과 같은 단계, 층 2: 제곱 뒤 단계)
const probe = new seal.Ciphertext()
encryptor.encryptSymmetric(enc(new Float64Array(S)), probe)
const p1 = d1.map(row => row.map(a => enc(a, probe.parmsId())))

// ---------- 암호화 추론 ----------
function encryptedInfer(pixels) {
  const slots = new Float64Array(S).map((_, k) => (k % 1024 < 784 ? pixels[k % 1024] : 0))
  const x = new seal.Ciphertext(); { const sp = enc(slots); encryptor.encryptSymmetric(sp, x); sp.delete() }
  const t0 = performance.now()
  // 층 1
  const baby = [x]; for (let b = 1; b < 16; b++) baby.push(rot(x, b))
  let T = null
  for (let g = 0; g < 8; g++) {
    let acc = null
    for (let b = 0; b < 16; b++) { const m = mulPlain(baby[b], p1[g][b]); if (!acc) acc = m; else { addInto(acc, m); m.delete() } }
    if (g > 0) { const r = rot(acc, 16 * g); acc.delete(); acc = r }
    if (!T) T = acc; else { addInto(T, acc); acc.delete() }
  }
  baby.forEach(c => c.delete())
  rescale(T)
  for (const s of [512, 256, 128]) { const r = rot(T, s); addInto(T, r); r.delete() }
  { const p = new seal.Plaintext(); encoder.encode(b1Tile, T.scale(), p); ev.plainModSwitchToInplace(p, T.parmsId()); ev.addPlainInplace(T, p); p.delete() }
  // 제곱
  ev.squareInplace(T); ev.relinearizeInplace(T, relin); rescale(T)
  // 층 2
  const baby2 = [T]; for (let k = 1; k < 16; k++) baby2.push(rot(T, k))
  let U = null
  for (let k = 0; k < 16; k++) { const pl = enc(d2[k], T.parmsId()); const m = mulPlain(baby2[k], pl); pl.delete(); if (!U) U = m; else { addInto(U, m); m.delete() } }
  baby2.forEach(c => c.delete())
  rescale(U)
  for (const s of [64, 32, 16]) { const r = rot(U, s); addInto(U, r); r.delete() }
  { const p = new seal.Plaintext(); encoder.encode(b2Tile, U.scale(), p); ev.plainModSwitchToInplace(p, U.parmsId()); ev.addPlainInplace(U, p); p.delete() }
  const ms = performance.now() - t0
  const out = new seal.Plaintext(); decryptor.decrypt(U, out)
  const logits = Array.from(encoder.decodeFloat64(out)).slice(0, 10)
  out.delete(); U.delete()
  return { logits, ms }
}

// ---------- MNIST 읽기 (선택) ----------
function readGz(p, off) { return new Uint8Array(zlib.gunzipSync(fs.readFileSync(p))).subarray(off) }
const items = samples.map(s => ({ label: s.label, pixels: s.pixels, src: 'samples' }))
if (MNIST && COUNT > 0) {
  const imgs = readGz(path.join(MNIST, 't10k-images-idx3-ubyte.gz'), 16), lbl = readGz(path.join(MNIST, 't10k-labels-idx1-ubyte.gz'), 8)
  for (let i = START; i < START + COUNT; i++) items.push({ label: lbl[i], pixels: Array.from(imgs.subarray(i * 784, (i + 1) * 784), v => v / 255), src: 'mnist#' + i })
}

// ---------- 실행 ----------
const argmax = a => a.indexOf(Math.max(...a))
let maxErr = 0, sumErr = 0, nAgree = 0, nCorrectEnc = 0, nCorrectPlain = 0, totMs = 0, maxAbsLogit = 0, minGap = Infinity
const worst = []
items.forEach((it, idx) => {
  const ref = plainLogits(it.pixels), { logits, ms } = encryptedInfer(it.pixels)
  const err = Math.max(...ref.map((v, i) => Math.abs(v - logits[i])))
  maxErr = Math.max(maxErr, err); sumErr += err; totMs += ms
  maxAbsLogit = Math.max(maxAbsLogit, ...ref.map(Math.abs))
  const sorted = [...ref].sort((a, b) => b - a); minGap = Math.min(minGap, sorted[0] - sorted[1])
  if (argmax(ref) === argmax(logits)) nAgree++
  if (argmax(logits) === it.label) nCorrectEnc++
  if (argmax(ref) === it.label) nCorrectPlain++
  worst.push([err, it.src])
  if (idx % 20 === 19) console.error(`... ${idx + 1}/${items.length}`)
})
worst.sort((a, b) => b[0] - a[0])
const n = items.length
console.log(JSON.stringify({
  params: { N, bits: BITS, scaleBits: SCALE_BITS }, images: n,
  maxLogitError: maxErr, meanMaxLogitError: sumErr / n,
  predictionAgree: `${nAgree}/${n}`, plainCorrect: `${nCorrectPlain}/${n}`, encCorrect: `${nCorrectEnc}/${n}`,
  maxAbsLogitInSet: maxAbsLogit, smallestTop1Top2Gap: minGap,
  meanComputeMs: Math.round(totMs / n), worst3: worst.slice(0, 3)
}, null, 2))
