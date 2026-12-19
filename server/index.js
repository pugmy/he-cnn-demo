// 이 서버는 비밀키를 다루지 않아요. 복호화·키 생성 객체를 만들지 마세요(docs/API.md 보안 원칙).
import express from 'express'
import pkg from './package.json' with { type: 'json' }
import { params } from './params.js'

const app = express()

app.get('/api/health', (req, res) => {
  // shortcut: 아직 모델이 없어 항상 false, B의 가중치를 읽는 코드가 생기면 실제 상태로 바꾸기
  res.json({ status: 'ok', modelLoaded: false, nodeSealVersion: pkg.dependencies['node-seal'] })
})

app.get('/api/params', (req, res) => {
  res.json(params)
})

// 데모는 노트북 한 대에서만 쓰므로 외부 기기 접속은 받지 않아요.
app.listen(3000, 'localhost', (err) => {
  if (err) throw err
  console.log('http://localhost:3000')
})
