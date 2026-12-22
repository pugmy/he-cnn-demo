// CNN/MLP 암호문 추론 측정: 서버가 실제로 쓰는 코드(server/infer.js의 createEngine)를 그대로 돌려 평문과 비교해요.
// 브라우저 역할(키 생성·암호화·복호화)은 여기서 해요. 사용법(모델 종류는 환경변수 MODEL이 params를 정해요):
//   MODEL=cnn node cnn_bench.mjs --model models/cnn_s2.json --images 1000 --label cnn-exp --out results/cnn_he.jsonl
//   MODEL=mlp node cnn_bench.mjs --model models/square_s2.json ...
import fs from 'node:fs'
import { createEngine, seal } from '../server/infer.js'
import { params } from '../server/params.js'
import { plainLogits } from '../server/plain.js'

const arg = (n, d) => { const i = process.argv.indexOf('--' + n); return i > 0 ? process.argv[i + 1] : d }
const modelPath = arg('model'), nImg = Number(arg('images', 200)), label = arg('label', 'cnn-exp'), out = arg('out', 'results/cnn_he.jsonl')
const test = JSON.parse(fs.readFileSync(arg('test', 'models/test1000.json')))
const W = JSON.parse(fs.readFileSync(modelPath))
const eng = createEngine(params, W)
if (!eng.modelLoaded()) throw new Error('모델 로드 실패')

const z = seal.ComprModeType.zstd, scale = 2 ** params.scaleBits
const t0 = performance.now()
const keygen = new seal.KeyGenerator(eng.context)
const relinB64 = keygen.createRelinKeysSerializable().saveToBase64(z)
const galoisB64 = keygen.createGaloisKeysSerializableWithSteps(Int32Array.from(params.galoisSteps)).saveToBase64(z)
const keygenMs = performance.now() - t0
const keys = eng.loadKeys(relinB64, galoisB64)
const encoder = new seal.CKKSEncoder(eng.context)
const encryptor = new seal.Encryptor(eng.context, keygen.createPublicKey(), keygen.secretKey())
const decryptor = new seal.Decryptor(eng.context, keygen.secretKey())
const argmax = (a) => a.indexOf(Math.max(...a))
const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length
const std = (a) => { const m = mean(a); return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / (a.length - 1)) }

const errs = [], ms = [], agree = [], encOk = [], plainOk = []
let inB = 0, outB = 0
for (let n = 0; n < nImg; n++) {
  const px = test.pixels[n], y = test.labels[n]
  const p = new seal.Plaintext(); encoder.encode(Float64Array.from({ length: params.slotCount }, (_, j) => (j % 1024 < 784 ? px[j % 1024] : 0)), scale, p)
  const inCt = encryptor.encryptSymmetricSerializable(p).saveToBase64(z)
  if (n === 0) inB = inCt.length
  const x = eng.loadCiphertext(inCt)
  const a = performance.now(); const o = eng.infer(x, keys); ms.push(performance.now() - a)
  if (n === 0) outB = o.saveToBase64(z).length
  const dec = new seal.Plaintext(); decryptor.decrypt(o, dec)
  const got = Array.from(encoder.decodeFloat64(dec)).slice(0, 10), ref = plainLogits(W, px)
  errs.push(Math.max(...ref.map((v, i) => Math.abs(v - got[i]))))
  agree.push(argmax(got) === argmax(ref)); encOk.push(argmax(got) === y); plainOk.push(argmax(ref) === y)
  p.delete(); x.delete(); o.delete(); dec.delete()
}
const warm = ms.length > 5 ? ms.slice(1) : ms // 첫 이미지는 wasm 예열이라 시간 통계에서 뺀다
const wilson = (k, n) => { const p = k / n, zc = 1.96, d = 1 + zc * zc / n, c = p + zc * zc / (2 * n), h = zc * Math.sqrt(p * (1 - p) / n + zc * zc / (4 * n * n)); return [(c - h) / d, (c + h) / d] }
const sum = (a) => a.filter(Boolean).length
const rec = {
  label, kind: params.model.kind, model: modelPath, images: nImg, polyModulusDegree: params.polyModulusDegree, coeffModulusBits: params.coeffModulusBits, scaleBits: params.scaleBits,
  galoisKeyCount: params.galoisSteps.length, encAccuracyOnSubset: sum(encOk) / nImg, encAccuracyCI95: wilson(sum(encOk), nImg), plainAccuracyOnSubset: sum(plainOk) / nImg,
  predictionAgree: sum(agree) / nImg, maxLogitError: Math.max(...errs), meanMaxLogitError: mean(errs), stdMaxLogitError: std(errs),
  meanComputeMsExact: mean(warm), stdComputeMs: std(warm), medianComputeMs: [...warm].sort((a, b) => a - b)[Math.floor(warm.length / 2)], minComputeMs: Math.min(...warm), keygenMs,
  galoisKeyBytesB64: galoisB64.length, relinKeyBytesB64: relinB64.length, inputCiphertextBytesB64: inB, outputCiphertextBytesB64: outB
}
fs.appendFileSync(out, JSON.stringify(rec) + '\n')
console.log(JSON.stringify(rec))
process.exit(0)
