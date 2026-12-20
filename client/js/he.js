// client/js/he.js: 브라우저에서 node-seal로 키 생성·암호화·복호화 (docs/API.md 기준)
// 비밀키(secretKey)는 이 모듈 안에만 있고 어디로도 보내지 않는다. 서버에는 relin키와 Galois키만 간다.
import SEAL from '/vendor/node-seal/index_throws.js' // 서버가 node_modules/node-seal/dist를 내보낸다(서버와 같은 7.1.0)

let st = null // { seal, params, context, encoder, encryptor, decryptor, scale, compr }

export async function createKeys(params) {
  const seal = await SEAL()
  const parms = new seal.EncryptionParameters(seal.SchemeType.ckks)
  parms.setPolyModulusDegree(params.polyModulusDegree)
  parms.setCoeffModulus(seal.CoeffModulus.Create(params.polyModulusDegree, Int32Array.from(params.coeffModulusBits)))
  const context = new seal.SEALContext(parms, true, seal.SecLevelType.tc128)
  if (!context.parametersSet()) throw new Error(context.parameterErrorMessage())

  const keygen = new seal.KeyGenerator(context)
  const secretKey = keygen.secretKey()
  const compr = seal.ComprModeType[params.compression]
  st = {
    seal, params, context, compr,
    scale: 2 ** params.scaleBits,
    encoder: new seal.CKKSEncoder(context),
    encryptor: new seal.Encryptor(context, keygen.createPublicKey(), secretKey), // 대칭 암호화(encryptSymmetric)만 쓴다
    decryptor: new seal.Decryptor(context, secretKey)
  }
  return {
    relinKeys: keygen.createRelinKeysSerializable().saveToBase64(compr),
    galoisKeys: keygen.createGaloisKeysSerializableWithSteps(Int32Array.from(params.galoisSteps)).saveToBase64(compr)
  }
}

// 784개 픽셀(0~1) -> 1024칸으로 채우고 4번 복사한 4096칸 -> 암호화 -> base64
export async function encryptImage(pixels784) {
  const { seal, params, encoder, encryptor, scale, compr } = st
  const { length, paddedLength } = params.input
  const slots = Float64Array.from({ length: params.slotCount }, (_, k) => (k % paddedLength < length ? pixels784[k % paddedLength] : 0))
  const plain = new seal.Plaintext()
  encoder.encode(slots, scale, plain)
  const ct = encryptor.encryptSymmetricSerializable(plain)
  const b64 = ct.saveToBase64(compr)
  plain.delete(); ct.delete()
  return b64
}

// 서버가 돌려준 암호문 -> 앞 output.length(10)칸이 logits
export async function decryptLogits(ciphertext) {
  const { seal, params, context, encoder, decryptor } = st
  const ct = new seal.Ciphertext()
  const plain = new seal.Plaintext()
  try {
    ct.loadFromBase64(context, ciphertext)
    decryptor.decrypt(ct, plain)
    return Array.from(encoder.decodeFloat64(plain)).slice(0, params.output.length)
  } finally { ct.delete(); plain.delete() }
}
