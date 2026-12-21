// CNN 암호문 추론 확인: 무작위 가중치로 여러 구조(필터·stride·채널)를 만들어 암호문 결과와 평문(float64) logits를 비교해요. 실행: node cnn-test.mjs
// 브라우저 역할(키 생성·암호화·복호화)을 혼자 하므로 KeyGenerator, Decryptor를 써요. 서버 코드에서는 쓰지 않아요.
import assert from 'node:assert/strict'
import { createEngine, seal } from './infer.js'
import { params as base, cnnGaloisSteps } from './params.js'
import { plainLogits } from './plain.js'

let seed = 12345
const rnd = () => { seed = (seed * 1664525 + 1013904223) % 4294967296; return seed / 4294967296 - 0.5 } // -0.5~0.5
const randomCnn = (k, stride, channels) => {
  const O = Math.floor((28 - k) / stride) + 1
  return {
    type: 'cnn',
    conv: { k, stride, channels, outSize: O,
      W: Array.from({ length: channels }, () => Array.from({ length: k }, () => Array.from({ length: k }, () => rnd() * 0.6))), b: Array.from({ length: channels }, () => rnd() * 0.2) },
    W2: Array.from({ length: 10 }, () => Array.from({ length: channels * O * O }, () => rnd() * 0.02)), b2: Array.from({ length: 10 }, () => rnd())
  }
}
const image = () => { const x = new Array(784).fill(0); for (let i = 0; i < 784; i++) if (Math.abs(rnd()) > 0.35) x[i] = rnd() + 0.5; return x } // 듬성듬성 0~1

for (const [k, stride, channels] of [[3, 1, 4], [3, 1, 8], [5, 2, 4], [5, 1, 8], [5, 2, 8]]) {
  const W = randomCnn(k, stride, channels)
  const params = { ...base, galoisSteps: cnnGaloisSteps(k), model: { ...base.model, kind: 'cnn' } }
  const eng = createEngine(params, W)
  assert.ok(eng.modelLoaded(), `${k},${stride},${channels}: 모델 로드`)
  const keygen = new seal.KeyGenerator(eng.context)
  const encoder = new seal.CKKSEncoder(eng.context)
  const encryptor = new seal.Encryptor(eng.context, keygen.createPublicKey(), keygen.secretKey())
  const decryptor = new seal.Decryptor(eng.context, keygen.secretKey())
  const z = seal.ComprModeType.zstd
  const keys = eng.loadKeys(keygen.createRelinKeysSerializable().saveToBase64(z), keygen.createGaloisKeysSerializableWithSteps(Int32Array.from(params.galoisSteps)).saveToBase64(z))
  let worst = 0, ms = 0
  for (let n = 0; n < 3; n++) {
    const x = image()
    const p = new seal.Plaintext(); encoder.encode(Float64Array.from({ length: 4096 }, (_, j) => x[j % 1024] ?? 0), 2 ** 35, p)
    const x_ct = eng.loadCiphertext(encryptor.encryptSymmetricSerializable(p).saveToBase64(z))
    const t0 = performance.now(); const out = eng.infer(x_ct, keys); ms += performance.now() - t0
    const dec = new seal.Plaintext(); decryptor.decrypt(out, dec)
    const got = Array.from(encoder.decodeFloat64(dec)).slice(0, 10), ref = plainLogits(W, x)
    const err = Math.max(...ref.map((v, i) => Math.abs(v - got[i]))); worst = Math.max(worst, err)
    assert.ok(err < 5e-3, `k${k} s${stride} c${channels}: 오차 ${err}`)
    // 복호화한 칸 중 10 이후는 0이어야 해요(채널·위치가 섞여 새는지 확인)
    assert.ok(Array.from(encoder.decodeFloat64(dec)).slice(10, 16).every((v) => Math.abs(v) < 5e-3))
    assert.equal(out.coeffModulusSize(), 1, '깊이 3을 다 써서 소수 1개만 남아야 해요')
    x_ct.delete(); out.delete(); p.delete(); dec.delete()
  }
  console.log(`k${k} stride${stride} 채널${channels}: 최대 오차 ${worst.toExponential(2)}, 평균 ${Math.round(ms / 3)}ms, 회전 키 ${params.galoisSteps.length}개`)
}
console.log('cnn-test 통과')
process.exit(0)
