// SEAL이 말하는 128비트 한도(coeffModulus 합계 최대 비트)를 직접 조회: RESULTS.md의 218/438 주장 확인용
import SEAL from 'node-seal'
const seal = await SEAL()
for (const n of [4096, 8192, 16384, 32768]) console.log(n, seal.CoeffModulus.MaxBitCount(n, seal.SecLevelType.tc128))
