// client/js/he.js (mock)
export async function createKeys(params) { return { relinKeys: 'MOCK_RELIN', galoisKeys: 'MOCK_GALOIS' } }
export async function encryptImage(pixels784) { return 'XqEQBAECAAA26wIA' + 'A'.repeat(1000) } // 가짜 base64
export async function decryptLogits(ciphertext) {
  return [-1.21, 0.35, 0.88, 1.02, -2.10, 0.12, -1.75, 4.63, 0.41, 1.57]
}
