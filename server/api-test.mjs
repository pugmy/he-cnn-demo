// 서버 API 확인: 브라우저 역할(키 생성·암호화·복호화)을 직접 하면서 실제 HTTP로 호출해요. 실행: npm test
// KeyGenerator와 Decryptor는 여기(테스트)에서만 써요. 서버 코드에는 없어요.
import assert from 'node:assert/strict'
import fs from 'node:fs'
import SEAL from 'node-seal'
import { modelKind } from './params.js'
import { plainLogits } from './plain.js'

process.env.PORT = '0' // 개발 서버(3000)와 겹치지 않게
const { server } = await import('./index.js')
await new Promise((r) => (server.listening ? r() : server.once('listening', r)))
const base = `http://localhost:${server.address().port}`
const call = async (method, path, body) => {
  const res = await fetch(base + path, { method, headers: { 'Content-Type': 'application/json' }, body: body && JSON.stringify(body) })
  return { status: res.status, body: res.status === 204 ? null : await res.json() }
}

const health = await call('GET', '/api/health')
assert.equal(health.body.modelLoaded, true)
const params = (await call('GET', '/api/params')).body
const statsFile = modelKind === 'mlp' ? '../model/stats.json' : '../model/stats_cnn.json'
assert.equal(params.model.plaintextAccuracy, modelKind === 'mlp' ? 0.9742 : JSON.parse(fs.readFileSync(new URL(statsFile, import.meta.url))).plaintextAccuracy)
assert.equal(params.model.kind, modelKind)
assert.match((await fetch(base + '/')).headers.get('content-type'), /html/) // client/index.html 서빙

const seal = await SEAL()
const parms = new seal.EncryptionParameters(seal.SchemeType.ckks)
parms.setPolyModulusDegree(params.polyModulusDegree)
parms.setCoeffModulus(seal.CoeffModulus.Create(params.polyModulusDegree, Int32Array.from(params.coeffModulusBits)))
const context = new seal.SEALContext(parms, true, seal.SecLevelType.tc128)
const keygen = new seal.KeyGenerator(context)
const encryptor = new seal.Encryptor(context, keygen.createPublicKey(), keygen.secretKey())
const decryptor = new seal.Decryptor(context, keygen.secretKey())
const encoder = new seal.CKKSEncoder(context)
const z = seal.ComprModeType.zstd
const relinKeys = keygen.createRelinKeysSerializable().saveToBase64(z)
const galoisKeys = keygen.createGaloisKeysSerializableWithSteps(Int32Array.from(params.galoisSteps)).saveToBase64(z)

// 에러 형식
assert.equal((await call('POST', '/api/session', {})).body.error.code, 'BAD_REQUEST')
assert.equal((await call('POST', '/api/session', { relinKeys: 'AAAA', galoisKeys: 'AAAA' })).body.error.code, 'INVALID_KEYS')
assert.equal((await call('POST', '/api/infer', { sessionId: 'nope', ciphertext: 'AAAA' })).body.error.code, 'SESSION_NOT_FOUND')

// 33MB 키 업로드(JSON 한도) -> 세션
const s = await call('POST', '/api/session', { relinKeys, galoisKeys })
assert.equal(s.status, 201, JSON.stringify(s.body))
const { sessionId } = s.body
assert.equal((await call('POST', '/api/infer', { sessionId, ciphertext: 'AAAA' })).body.error.code, 'INVALID_CIPHERTEXT')

// 암호화 추론 vs 평문 (tests/samples.json 앞 5장)
const W = JSON.parse(fs.readFileSync(new URL(modelKind === 'mlp' ? '../model/weights.json' : '../model/weights_cnn.json', import.meta.url)))
const plain = (x) => plainLogits(W, x)
const samples = JSON.parse(fs.readFileSync(new URL('../tests/samples.json', import.meta.url))).slice(0, 5)
for (const { pixels, label } of samples) {
  const slots = Float64Array.from({ length: params.slotCount }, (_, k) => (k % 1024 < 784 ? pixels[k % 1024] : 0))
  const p = new seal.Plaintext(); encoder.encode(slots, 2 ** params.scaleBits, p)
  const ciphertext = encryptor.encryptSymmetricSerializable(p).saveToBase64(z)
  const r = await call('POST', '/api/infer', { sessionId, ciphertext })
  assert.equal(r.status, 200, JSON.stringify(r.body))
  const ct = new seal.Ciphertext(); ct.loadFromBase64(context, r.body.ciphertext)
  const out = new seal.Plaintext(); decryptor.decrypt(ct, out)
  const logits = Array.from(encoder.decodeFloat64(out)).slice(0, 10)
  const ref = plain(pixels)
  const err = Math.max(...ref.map((v, i) => Math.abs(v - logits[i])))
  const argmax = (a) => a.indexOf(Math.max(...a))
  assert.ok(err < 0.01, `logits 오차 ${err}`)
  assert.equal(argmax(logits), argmax(ref))
  console.log(`label ${label} pred ${argmax(logits)} err ${err.toExponential(2)} compute ${r.body.timingMs.compute}ms`)
}

assert.equal((await call('DELETE', `/api/session/${sessionId}`)).status, 204)
assert.equal((await call('POST', '/api/infer', { sessionId, ciphertext: 'AAAA' })).body.error.code, 'SESSION_NOT_FOUND')
assert.equal((await call('DELETE', '/api/session/none')).status, 204)
console.log('api-test 통과')
process.exit(0)
