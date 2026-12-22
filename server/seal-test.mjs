// CKKS 동작 확인: 암호화 → 제곱 → relinearize → rescale → 복호화. 실행: npm test
// 브라우저 역할까지 혼자 하는 테스트라서 KeyGenerator와 Decryptor를 써요. 서버 코드에서는 쓰지 않아요.
import assert from 'node:assert/strict'
import SEAL from 'node-seal'
import { params } from './params.js'

const seal = await SEAL()
const parms = new seal.EncryptionParameters(seal.SchemeType.ckks)
parms.setPolyModulusDegree(params.polyModulusDegree)
parms.setCoeffModulus(seal.CoeffModulus.Create(params.polyModulusDegree, Int32Array.from(params.coeffModulusBits)))
const context = new seal.SEALContext(parms, true, seal.SecLevelType.tc128)
assert.ok(context.parametersSet(), context.parameterErrorMessage())

const scale = 2 ** params.scaleBits
const encoder = new seal.CKKSEncoder(context)
assert.equal(encoder.slotCount(), params.slotCount)

const keygen = new seal.KeyGenerator(context)
const secretKey = keygen.secretKey()
const relinKeys = keygen.createRelinKeys()
const encryptor = new seal.Encryptor(context, keygen.createPublicKey(), secretKey)
const decryptor = new seal.Decryptor(context, secretKey)
const evaluator = new seal.Evaluator(context)

// -2 ~ 2 사이 값으로 4096칸을 모두 채움
const input = Float64Array.from({ length: params.slotCount }, (_, i) => (4 * i) / (params.slotCount - 1) - 2)
const plain = new seal.Plaintext()
encoder.encode(input, scale, plain)

const ct = new seal.Ciphertext()
encryptor.encryptSymmetric(plain, ct)
const primesBefore = ct.coeffModulusSize()

evaluator.squareInplace(ct)
assert.equal(ct.size(), 3, '제곱하면 암호문 조각이 3개')
evaluator.relinearizeInplace(ct, relinKeys)
assert.equal(ct.size(), 2, 'relinearize하면 다시 2개')
evaluator.rescaleToNextInplace(ct)
assert.equal(ct.coeffModulusSize(), primesBefore - 1, 'rescale하면 소수 1개를 씀')

const result = new seal.Plaintext()
decryptor.decrypt(ct, result)
const output = encoder.decodeFloat64(result)

const maxError = input.reduce((max, x, i) => Math.max(max, Math.abs(output[i] - x * x)), 0)
assert.ok(maxError < 1e-3, `오차가 너무 큼: ${maxError}`)

console.log(`OK: 4096칸 제곱, 최대 오차 ${maxError.toExponential(2)}`)
console.log(`예: ${input[0]}² → ${output[0].toFixed(6)}, rescale 뒤 scale 2^${Math.log2(ct.scale()).toFixed(4)}`)
