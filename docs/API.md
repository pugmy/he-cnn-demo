# docs/API.md 초안: CKKS 동형암호 MNIST 데모

Dec 11, 2026 · @안패밀리

## 한눈에 보기

브라우저가 숫자 이미지를 암호화해 보내면, 서버는 비밀키 없이 암호문 그대로 모델을 계산해 돌려주고(기본은 합성곱 → x² → 완전연결 CNN, `MODEL=mlp`로 켜면 예전 FC 784-128-x²-10), 브라우저만 결과(logits 10개)를 풀어 볼 수 있어요. 이 문서는 node-seal 7.1.0(Microsoft SEAL 4.7.3) 기준이고, 아래 파라미터는 실제로 Node에서 암호화 추론을 돌려 확인한 값이에요.

| 엔드포인트 | 하는 일 | 언제 부르나 |
| --- | --- | --- |
| GET /api/health | 서버가 살아 있는지 확인 | 페이지 열 때 |
| GET /api/params | CKKS 설정·모델 모양·회전 목록을 받아옴 | 페이지 열 때 1번 |
| POST /api/session | 공개 평가키(relin키, Galois키)를 올리고 sessionId를 받음 | 키 만든 뒤 1번 |
| POST /api/infer | 암호화된 이미지를 보내고 암호화된 logits를 받음 | 추론할 때마다 |
| DELETE /api/session/:id | 서버가 들고 있는 키를 지움 | 페이지 닫을 때(선택) |

한 번의 추론은 이렇게 흘러가요.

1. **브라우저**: GET /api/params로 설정을 받고, 같은 설정으로 SEALContext와 키를 만들어요. 비밀키는 브라우저 메모리에만 있어요.
2. **브라우저 → 서버**: relin키와 Galois키를 POST /api/session으로 1번 올려요(약 34MB).
3. **브라우저**: 28×28 이미지를 784개 숫자로 펴고, 1024칸으로 채운 뒤 4번 복사해 4096칸 하나에 담아 암호화해요(약 250KB).
4. **서버**: 받은 암호문에 W1 곱 → +b1 → 제곱 → W2 곱 → +b2를 계산해요. 비밀키가 없으니 중간값도 결과도 볼 수 없어요.
5. **브라우저**: 돌아온 암호문(약 150KB)을 비밀키로 풀어 앞 10칸을 logits로 쓰고, 가장 큰 값이 예측 숫자예요. softmax가 필요하면 브라우저에서 계산해요.

## 보안 원칙: 비밀키는 브라우저 밖으로 나가지 않아요

비밀키(secretKey)는 어떤 요청에도 넣지 않아요. 서버 코드에는 Decryptor와 KeyGenerator를 아예 만들지 않아요. 서버가 받는 건 계산에 필요한 공개 평가키 두 가지뿐이에요.

| 키 | 서버에 보내나 | 왜 필요한가 | 크기(zstd+base64) |
| --- | --- | --- | --- |
| secretKey | 절대 안 보냄 | 복호화용. 브라우저만 가짐 | - |
| publicKey | 안 보냄 | 브라우저가 비밀키로 직접 암호화(대칭 암호화)하므로 서버는 쓸 일이 없음 | - |
| relinKeys | 보냄 | x² 뒤 암호문 크기를 원래대로 줄이는 relinearize에 필요 | 약 1.3MB |
| galoisKeys | 보냄 | 암호문 안의 칸을 회전(rotateVector)하는 데 필요. 25개 회전 칸수만 만듦 | 약 33MB |

- 브라우저는 `encryptor.encryptSymmetricSerializable()`로 암호화해요. 같은 보안 수준에서 공개키 암호화보다 전송 크기가 거의 절반이에요.
- 서버 로그에는 암호문 내용을 찍지 않고 크기와 처리 시간만 남겨요.
- 서버는 결과를 풀 수 없으니, 정확도는 브라우저가 복호화한 logits로만 확인해요. 그게 이 데모가 보여주려는 점이에요.
- 데모 화면에서 "서버가 본 것"으로 암호문 앞부분(base64 몇십 글자)과 크기를 보여주면 프라이버시를 설명하기 좋아요.

## CKKS 파라미터와 곱셈 깊이

기본값은 polyModulusDegree 8192, coeffModulus \[50, 35, 35, 35, 60\]비트, scale 2^35, 보안 수준 128비트(tc128)이에요. 곱셈 깊이 3을 담으면서 8192의 128비트 보안 한도인 합계 218비트 안에 들어오는 조합이에요(합계 215비트).

**깊이가 3인 이유.** CKKS에서는 곱셈을 한 번 할 때마다 rescale로 소수 하나를 써요. 이 모델에는 곱셈이 줄지어 있는 단계가 세 번 있어요.

1. W1 · x: 암호문 × 평문 가중치 곱(multiplyPlain) → rescale 1회
2. (…+b1)²: 암호문 × 암호문 제곱(square) → relinearize → rescale 1회
3. W2 · h: 암호문 × 평문 가중치 곱 → rescale 1회

덧셈(b1, b2)과 회전은 깊이를 쓰지 않아요. 그래서 소수는 "결과를 담을 첫 소수(50) + scale 크기의 중간 소수 3개(35×3) + 키 교환용 특수 소수(60)"으로 5개가 돼요. 중간 소수를 scale과 같은 35비트로 맞춰야 rescale 뒤 scale이 거의 그대로 유지돼요.

후보 설정을 같은 랜덤 가중치로 암호화 추론해 평문 계산과 비교했어요(Node 22, node-seal 7.1.0, 추론 시간은 서버 계산만).

| 설정 | 합계 비트 | logits 최대 오차 | 추론 시간 | 암호문 입력 | Galois키 |
| --- | --- | --- | --- | --- | --- |
| **8192, \[50,35,35,35,60\], 2^35 (기본값)** | 215 | 0.00012 | 약 0.5초 | 188KB | 25MB |
| 8192, \[60,30,30,30,60\], 2^30 | 210 | 0.0011 | 약 0.5초 | 171KB | 24MB |
| 8192, \[60,40,40,40,38\], 2^40 | 218 | 1.1 (쓸 수 없음) | 약 0.5초 | 211KB | 26MB |
| 16384, \[60,40,40,40,60\], 2^40 | 240 | 0.000025 | 약 1.0초 | 417KB | 55MB |

logits 크기가 최대 약 2.5일 때 오차 0.0001 정도는 예측 숫자를 바꾸지 않아요. 흔히 보는 \[60,40,40,40,60\]은 240비트라서 8192에서는 SEAL이 거부하고, 쓰려면 16384로 올려야 해서 크기와 시간이 두 배가 돼요. 실제 학습된 가중치로는 B가 다시 재야 해요.

코드에서 만드는 법이에요. 비트 배열은 꼭 Int32Array여야 해요(일반 배열은 `expected Int32Array` 에러).

```javascript
import SEAL from 'node-seal'
const seal = await SEAL()
const parms = new seal.EncryptionParameters(seal.SchemeType.ckks)
parms.setPolyModulusDegree(8192)
parms.setCoeffModulus(seal.CoeffModulus.Create(8192, Int32Array.from([50, 35, 35, 35, 60])))
const context = new seal.SEALContext(parms, true, seal.SecLevelType.tc128)
if (!context.parametersSet()) throw new Error(context.parameterErrorMessage())
const scale = 2 ** 35
```

평문 가중치는 곱하기 전에 `evaluator.plainModSwitchToInplace(plain, ct.parmsId())`로 암호문과 같은 단계에 맞춰야 해요. rescale 뒤에는 `ct.setScale(2 ** 35)`로 scale을 다시 맞춰 두면 덧셈이 깨지지 않아요(이때 생기는 오차는 위 표의 측정값에 포함돼 있어요).

## 행렬-벡터 곱 방식과 Galois키

행렬-벡터 곱은 대각선(diagonal) 방식에 baby-step/giant-step(BSGS)을 섯어 계산하고, 그러면 회전 칸수 25개의 Galois키만 있으면 돼요. 칸 하나마다 따로 암호화하지 않고 4096칸짜리 암호문 하나에 통째로 담아서, "칸끼리 곱하기"와 "칸 회전하기"만으로 행렬 곱을 만드는 거예요.

**칸 배치(브라우저와 서버가 같아야 함).**

- 입력: 784칸 뒤에 0을 채워 1024칸으로 만들고, 그걸 4번 이어 붙여 4096칸을 채워요. 즉 `slot[k] = k % 1024 < 784 ? pixel[k % 1024] : 0`.
- 픽셀 값은 0\~1로 나눋니다(학습 때 정규화를 다르게 했다면 B가 맞춰 알려주기).
- 출력: 복호화한 4096칸 중 앞 10칸(0\~9)이 숫자 0\~9의 logits예요.

**서버 계산 순서.**

1. 층 1 (128×1024): 입력을 1\~15칸 회전해 baby step 16개를 만들고, 대각선 128개와 곱해 더해요. giant step은 16, 32, …, 112칸 회전이에요. 그 뒤 512, 256, 128칸 회전해 더하면 128개 결과가 128칸 주기로 반복돼요.
2. +b1 더하고 제곱 → relinearize → rescale.
3. 층 2 (16×128, 출력 10개를 16으로 채움): 같은 방식으로 대각선 16개 곱하고, 64, 32, 16칸 회전해 더해요. +b2.

서버가 쓰는 회전 칸수(galoisSteps)는 이 25개예요. 브라우저는 `keygen.createGaloisKeysSerializableWithSteps(Int32Array.from(steps))`로 이 칸수에 대한 키만 만들어요.

```json
[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,32,48,64,80,96,112,128,256,512]
```

목록에 없는 칸수로 회전하면 node-seal이 `Galois key not present` 에러를 내요(2의 거듭제곱 키만 주고 나머지를 자동으로 조합해 주지 않아요). 그래서 이 목록은 GET /api/params가 내려주고, 브라우저는 그대로 써요. 기본 `createGaloisKeys()`(칸수 지정 없음)는 쓰지 않아요.

대각선 평문은 서버가 모델을 읽을 때 미리 만들어 두면 요청마다 다시 인코딩하지 않아도 돼요. 층 1은 회전 약 25번과 평문 곱 128번이고, 측정한 추론 0.5초의 대부분이 여기서 나와요.

## 모델 선택과 CNN 계산 (추가)

서버는 환경변수 `MODEL`로 모델을 골라요. 기본은 `cnn`(`model/weights_cnn.json`), `MODEL=mlp`면 예전 `model/weights.json`이에요. 둘 다 곱셈 깊이 3이라 같은 파라미터(N=8192, [50,35,35,35,60], scale 2^35)를 써요. GET /api/params의 `model.kind`(`cnn` 또는 `mlp`)와 `galoisSteps`가 모델에 따라 달라지고, 입력·출력 모양은 같아요(위 규칙 그대로).

CNN 가중치 파일 모양: `{ "type": "cnn", "conv": { "k", "stride", "channels", "outSize", "W": [채널][k][k], "b": [채널] }, "W2": [10][채널·outSize²], "b2": [10] }`. 완전연결의 입력 순서는 (채널, y', x')예요. 지금 데모는 필터 5×5, stride 1, 채널 8개(출력 24×24)예요.

**칸 배치.** 입력은 1024칸(`y*28+x`)을 4번 복사한 4096칸이에요. 합성곱 출력 위치 (y',x')는 "그 창이 시작하는 입력 칸" `p = stride·(28y'+x')`에 놓여요. 그러면 탭 (ky,kx)는 입력을 `ky·28+kx`칸 돌려 가중치와 곱하는 것뿐이에요. 채널 4개는 4096칸의 서로 다른 1024칸 블록(채널 번호 mod 4)에 담겨 암호문 하나가 되고(어느 블록에 쓸지는 평문 가중치가 정해요, 유효하지 않은 칸의 가중치는 0), 채널이 8개면 암호문 둘이에요.

**서버 계산 순서(곱셈 깊이 3).**

1. 합성곱(깊이 1): baby = 입력을 1\~k−1칸 회전, 줄(ky)마다 baby와 평문을 곱해 더한 뒤 `28·ky`칸 회전(giant)해서 합쳐요. rescale 뒤 편향을 더해요.
2. 제곱(깊이 1): 제곱 → relinearize → rescale. 암호문마다 한 번씩이에요.
3. 완전연결(깊이 1): 16 × (4096·암호문 수) 행렬을 대각선 16개로 나눠(baby 4 × giant 4: 1\~3칸, 4·8·12칸 회전) 곱해 더하고, 마지막에 2048, 1024, …, 16칸 회전해 16칸 주기로 접어 더해요. +b2. 결과는 앞 10칸이에요.

회전 칸수(`galoisSteps`)는 필터 크기 k가 정해요: `1..k-1`, `28·(1..k-1)`, `1,2,3,4,8,12,16,32,64,128,256,512,1024,2048`의 합집합이고, k=5면 이 18개예요(`server/params.js`의 `cnnGaloisSteps`). 키가 MLP(25개)보다 적어서 Galois 키가 더 작아요.

## 직렬화·인코딩·크기

모든 키와 암호문은 `saveToBase64(seal.ComprModeType.zstd)`로 만든 base64 문자열을 JSON에 넣어 주고받아요. 받는 쪽은 `loadFromBase64(context, 문자열)`로 되살려요. 바이너리보다 약 33% 커지지만, 초보 팀원도 fetch와 `express.json()` 하나로 다룰 수 있어서 기본값으로 골랐어요.

| 데이터 | 방향 | 만드는 코드 | base64 크기 |
| --- | --- | --- | --- |
| galoisKeys | 브라우저 → 서버, 세션당 1번 | `keygen.createGaloisKeysSerializableWithSteps(...)` | 약 33MB |
| relinKeys | 브라우저 → 서버, 세션당 1번 | `keygen.createRelinKeysSerializable()` | 약 1.3MB |
| 입력 암호문 | 브라우저 → 서버, 추론마다 | `encryptor.encryptSymmetricSerializable(plain)` | 약 250KB |
| 결과 암호문 | 서버 → 브라우저, 추론마다 | `ct.saveToBase64(...)` | 약 150KB |

- Express 기본 JSON 한도는 100KB라서 그대로 두면 413 에러가 나요. `app.use(express.json({ limit: '64mb' }))`로 늘려 주세요.
- 브라우저에서 키 생성은 약 0.6초, 33MB 업로드도 데모는 노트북 한 대에서 로컬로 돌리기로 해서 금방 끝나요. 그래도 1\~2초 걸릴 수 있으니 화면에 "키 업로드 중" 표시를 넣어 주세요.
- 브라우저와 서버의 node-seal 버전을 똑같이 고정해 주세요(`"node-seal": "7.1.0"`). 직렬화 형식이 SEAL 버전에 묶여 있어요.
- node-seal 7은 객체를 `new seal.Ciphertext()`처럼 만들고, 다 쓴 객체는 `.delete()`(Node 24 이상이면 `using`)로 풀어 줘야 메모리가 새지 않아요. 인터넷에 있는 옛 버전 예제(`seal.CipherText()`처럼 new 없이 쓰는 것)는 그대로 안 돌아가요.
- 브라우저는 WebAssembly SIMD와 예외 처리를 지원해야 해요. 최신 Chrome·Edge·Firefox면 돼요.

## 엔드포인트 상세

모든 요청·응답은 `Content-Type: application/json`이고, 시간은 밀리초(ms), 크기는 바이트예요. 서버 주소는 기본 `http://localhost:3000`이고, 웹 화면도 같은 Express가 `public/` 폴더에서 내보내요(같은 주소라 CORS 설정 불필요).

### GET /api/health

서버와 모델이 준비됐는지 알려줘요.

```json
{ "status": "ok", "modelLoaded": true, "nodeSealVersion": "7.1.0" }
```

### GET /api/params

브라우저가 똑같은 SEALContext와 키를 만들 수 있도록 설정을 내려줘요. 브라우저는 이 값을 코드에 따로 적지 말고 여기서 읽어요.

```json
{
  "scheme": "ckks",
  "polyModulusDegree": 8192,
  "coeffModulusBits": [50, 35, 35, 35, 60],
  "scaleBits": 35,
  "securityLevel": 128,
  "compression": "zstd",
  "slotCount": 4096,
  "galoisSteps": [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,32,48,64,80,96,112,128,256,512],
  "input": { "length": 784, "paddedLength": 1024, "replicas": 4, "pixelRange": [0, 1] },
  "output": { "length": 10, "labels": ["0","1","2","3","4","5","6","7","8","9"] },
  "model": { "name": "fc-784-128-sq-10", "layers": ["fc 784→128", "x^2", "fc 128→10"], "plaintextAccuracy": 0.9742 }
}
```

`plaintextAccuracy`는 B가 학습을 마치면 평문 테스트 정확도(예: 0.97)를 넣어요. 화면에서 "암호화 전후 정확도 비교"에 써요.

### POST /api/session

평가키를 올리고 세션을 열어요. 서버는 키를 메모리에만 두고, 30분 동안 안 쓰면 지워요. 디스크에는 저장하지 않아요.

요청:

```json
{
  "relinKeys": "<base64, 약 1.3MB>",
  "galoisKeys": "<base64, 약 33MB>"
}
```

응답(201):

```json
{
  "sessionId": "3f6c1a2e-8b1d-4c2a-9f0e-1b2c3d4e5f60",
  "expiresInSec": 1800,
  "timingMs": { "loadKeys": 190 }
}
```

### POST /api/infer

암호화된 이미지 하나를 추론해요. 요청 하나에 이미지 하나예요.

요청:

```json
{
  "sessionId": "3f6c1a2e-8b1d-4c2a-9f0e-1b2c3d4e5f60",
  "ciphertext": "<base64, 약 250KB>"
}
```

응답(200):

```json
{
  "ciphertext": "<base64, 약 150KB>",
  "outputLength": 10,
  "timingMs": { "load": 8, "compute": 480, "total": 495 },
  "bytes": { "request": 255000, "response": 153000 }
}
```

서버는 결과를 볼 수 없으니 응답에 예측 숫자나 logits는 없어요. `timingMs`와 `bytes`는 데모의 "비용" 화면에 그대로 보여 주면 돼요.

### DELETE /api/session/:sessionId

서버 메모리에서 키를 지워요. 응답은 204(본문 없음)이고, 이미 없는 세션이어도 204예요.

## 에러 형식

에러는 항상 같은 모양의 JSON과 알맞은 HTTP 상태 코드로 돌려줘요. 화면은 `message`를 그대로 보여 주고, `code`로 다음 행동(세션 다시 열기 등)을 정해요.

```json
{ "error": { "code": "SESSION_NOT_FOUND", "message": "세션이 없거나 만료됐어요. 키를 다시 올려 주세요." } }
```

| code | HTTP | 언제 | 화면에서 할 일 |
| --- | --- | --- | --- |
| BAD\_REQUEST | 400 | 필드가 빠졌거나 base64가 아님 | 개발자 확인용 메시지 표시 |
| INVALID\_KEYS | 400 | 키를 loadFromBase64로 못 읽음(파라미터가 다름 등) | /api/params 다시 받고 키 재생성 |
| INVALID\_CIPHERTEXT | 400 | 암호문을 못 읽거나 파라미터가 다름 | 다시 암호화해서 재시도 |
| SESSION\_NOT\_FOUND | 404 | sessionId가 없거나 30분 지나 만료 | POST /api/session 다시 호출 후 재시도 |
| PAYLOAD\_TOO\_LARGE | 413 | 본문이 64MB 초과 | 개발자 확인용 메시지 표시 |
| MODEL\_NOT\_READY | 503 | 서버가 아직 가중치를 못 읽음 | 잠시 후 재시도 |
| INTERNAL | 500 | 그 밖의 SEAL 예외 등 | "서버 오류" 표시 |

서버가 이 JSON을 주지 못하는 경우(Express 앞단의 413, 프록시의 HTML 에러 페이지 등)도 있어서, 화면의 `call()`은 응답을 글자로 먼저 읽고 JSON이 아니거나 `error`가 없으면 HTTP 상태로 `code`와 `message`를 만들어요(413 → PAYLOAD\_TOO\_LARGE, 503 → MODEL\_NOT\_READY, 5xx → INTERNAL, 그 밖은 HTTP\_상태코드).

node-seal 예외는 `[ 'std::invalid_argument', 'Galois key not present' ]`처럼 배열 모양으로 나와요. 서버는 이걸 잡아서 위 코드 중 하나로 바꾸고, 원문은 서버 로그에만 남겨요.

## Mock: 서버 없이 웹 화면 만들기

C는 아래 `client/js/api.js`를 그대로 쓰고 `USE_MOCK = true`로 두면, 서버와 node-seal 없이도 화면 흐름을 전부 만들 수 있어요. 서버가 준비되면 `false`로만 바꾸면 돼요. mock도 실제와 비슷한 시간만큼 기다려서 로딩 표시를 미리 확인할 수 있어요.

```javascript
// client/js/api.js
const USE_MOCK = true // 서버가 준비되면 false로 바꾸기
const wait = (ms) => new Promise((r) => setTimeout(r, ms))

const MOCK_PARAMS = {
  scheme: 'ckks', polyModulusDegree: 8192, coeffModulusBits: [50, 35, 35, 35, 60],
  scaleBits: 35, securityLevel: 128, compression: 'zstd', slotCount: 4096,
  galoisSteps: [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,32,48,64,80,96,112,128,256,512],
  input: { length: 784, paddedLength: 1024, replicas: 4, pixelRange: [0, 1] },
  output: { length: 10, labels: ['0','1','2','3','4','5','6','7','8','9'] },
  model: { name: 'fc-784-128-sq-10', layers: ['fc 784→128', 'x^2', 'fc 128→10'], plaintextAccuracy: 0.97 }
}

async function call(method, path, body) {
  const res = await fetch(path, {
    method, headers: { 'Content-Type': 'application/json' },
    body: body ? JSON.stringify(body) : undefined
  })
  if (res.status === 204) return null
  // 413이나 프록시의 HTML 에러 페이지처럼 JSON이 아닌 응답도 올 수 있어서 먼저 글자로 읽는다
  const text = await res.text()
  let data = null
  try { data = text ? JSON.parse(text) : null } catch { data = null }
  if (!res.ok) {
    const err = data && data.error
    const message = (err && err.message) || statusMessage(res.status)
    const code = (err && err.code) || statusCode(res.status)
    throw Object.assign(new Error(message), { code, status: res.status })
  }
  if (data === null) throw Object.assign(new Error('서버 응답을 읽을 수 없어요.'), { code: 'BAD_RESPONSE', status: res.status })
  return data
}

// 서버가 { error: { code, message } }를 주지 못했을 때 상태 코드로 대신 만드는 메시지
function statusMessage(status) {
  if (status === 413) return '보내는 데이터가 너무 커요. 서버의 요청 크기 제한을 확인해 주세요. (413)'
  if (status === 404) return '요청한 주소를 찾을 수 없어요. (404)'
  if (status === 503) return '서버가 아직 준비되지 않았어요. 잠시 후 다시 시도해 주세요. (503)'
  if (status >= 500) return `서버 오류가 났어요. (${status})`
  return `요청이 실패했어요. (${status})`
}

function statusCode(status) {
  if (status === 413) return 'PAYLOAD_TOO_LARGE'
  if (status === 503) return 'MODEL_NOT_READY'
  if (status >= 500) return 'INTERNAL'
  return 'HTTP_' + status
}

export async function getParams() {
  if (USE_MOCK) { await wait(100); return MOCK_PARAMS }
  return call('GET', '/api/params')
}

export async function openSession(relinKeys, galoisKeys) {
  if (USE_MOCK) { await wait(1500); return { sessionId: 'mock-session', expiresInSec: 1800, timingMs: { loadKeys: 190 } } }
  return call('POST', '/api/session', { relinKeys, galoisKeys })
}

export async function infer(sessionId, ciphertext) {
  if (USE_MOCK) {
    await wait(500)
    return { ciphertext: 'MOCK:' + ciphertext.slice(0, 40), outputLength: 10,
      timingMs: { load: 8, compute: 480, total: 495 }, bytes: { request: 255000, response: 153000 } }
  }
  return call('POST', '/api/infer', { sessionId, ciphertext })
}
```

암호화·복호화는 A가 `client/js/he.js`에 `encryptImage(pixels784)`와 `decryptLogits(ciphertext)` 두 함수로 만들어 줄 거예요. 그전까지 C는 이렇게 가짜로 두면 돼요. 예시 logits는 숫자 7이 가장 큰 경우예요.

```javascript
// client/js/he.js (mock)
export async function createKeys(params) { return { relinKeys: 'MOCK_RELIN', galoisKeys: 'MOCK_GALOIS' } }
export async function encryptImage(pixels784) { return 'XqEQBAECAAA26wIA' + 'A'.repeat(1000) } // 가짜 base64
export async function decryptLogits(ciphertext) {
  return [-1.21, 0.35, 0.88, 1.02, -2.10, 0.12, -1.75, 4.63, 0.41, 1.57]
}
```

화면에 보여 주면 좋은 것: 예측 숫자(logits 중 가장 큰 칸), 숫자별 막대(softmax는 브라우저에서 계산), "서버가 본 것"(암호문 앞 40글자와 크기), 비용(키 업로드 크기, `timingMs`, `bytes`).

## 결정 필요

아래는 위 문서에서 기본값으로 골라 둔 것들이에요. 바꾸면 해당 섹션도 같이 고쳐야 해요.

- [ ] **파라미터 확정(A, B)**: 8192 / \[50,35,35,35,60\] / 2^35로 갈지, 여유를 두고 16384 / \[60,40,40,40,60\] / 2^40(크기·시간 2배)로 갈지. B가 실제 가중치로 암호화 추론 오차와 정확도를 재서 정하면 돼요.
- [ ] **입력 정규화(B)**: 픽셀을 0\~1로만 나눌지, 학습 때 평균·표준편차 정규화를 추가로 했는지. 브라우저와 학습 코드가 같아야 해요.
- [x] **키 전송 크기(A): 결정됨**

  세미나 데모는 노트북 한 대에서 로컬(localhost)로 돌려요. 청중 기기의 와이파이 접속은 하지 않아요. 그래서 Galois키 약 33MB를 지금처럼 JSON으로 보내도 문제없고, 바이너리 업로드나 키 줄이기는 하지 않아요.
- [ ] **node-seal·Node 버전(A)**: `npm ls node-seal`로 설치된 버전이 7.1.0인지 확인하고 package.json에 고정. `using`을 쓸 거면 Node 24 이상, 아니면 `.delete()`로 통일.
- [ ] **세션 정책(A)**: 메모리 보관, 30분 만료, 동시 세션 최대 5개(세션당 키 약 30MB)면 충분한지.
- [ ] **화면 배포(A, C)**: 웹 화면을 Express의 `public/`에서 같이 내보낼지(기본값, CORS 불필요), 따로 띄울지.
- [ ] **파일 담당(팀)**: 이 문서를 repo의 docs/API.md로 옮기고, 바뀔 때는 A가 고치는 것으로 할지.

## 참고

- [node-seal (npm)](https://www.npmjs.com/package/node-seal): 7.1.0, Microsoft SEAL 4.7.3 기반. 이 문서의 함수 이름은 이 버전의 타입 정의(seal\_throws.d.ts)에서 확인했어요.
- [s0l0ist/node-seal (GitHub)](https://github.com/s0l0ist/node-seal): README와 테스트 코드.
- [Microsoft SEAL 예제](https://github.com/microsoft/SEAL/tree/main/native/examples): CKKS 기본 개념(rescale, 회전).
