// Run with node --test reports/worker.test.mjs. All GitHub calls are in-memory.
import assert from 'node:assert/strict'
import test from 'node:test'
import worker from './worker.mjs'

const url = 'https://example.invalid/report'
const repo = 'Mashir0ch/PoligonLoot-Reports'
const image = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII='
const data = {version:'2.34',selection:image,result:image}
const settings = {GITHUB_TOKEN:'synthetic',LIMIT:{limit:async () => ({success:true})}}
function post(payload=data) {
  const body = JSON.stringify(payload)
  return new Request(url,{method:'POST',body,headers:{
    'Content-Type':'application/json','Content-Length':String(Buffer.byteLength(body)),
    'User-Agent':'PoligonLoot/'+payload.version,Accept:'application/json'
  }})
}

test('rejects non-POST probes, invalid input and rate limits before storage', async t => {
  const calls = t.mock.method(globalThis,'fetch',async () => { throw Error('unexpected request') })
  for (const method of ['GET','HEAD']) {
    assert.equal((await worker.fetch(new Request(url,{method}),settings)).status,404)
  }
  assert.equal((await worker.fetch(new Request(url+'/other',post()),settings)).status,404)
  assert.equal((await worker.fetch(post({...data,result:'bad'}),settings)).status,400)
  assert.equal((await worker.fetch(post(),{})).status,503)
  const tooLarge = post()
  tooLarge.headers.set('Content-Length','4100001')
  assert.equal((await worker.fetch(tooLarge,settings)).status,413)
  const limited = {...settings,LIMIT:{limit:async () => ({success:false})}}
  assert.equal((await worker.fetch(post(),limited)).status,429)
  assert.equal(calls.mock.callCount(),0)
})

test('requires the designated private repository', async t => {
  const calls = t.mock.method(globalThis,'fetch',async () => Response.json({full_name:repo,private:false}))
  assert.equal((await worker.fetch(post(),settings)).status,403)
  assert.equal(calls.mock.callCount(),1)
})

test('saves both images before creating one issue and confirming its number', async t => {
  const history = []
  t.mock.method(globalThis,'fetch',async (target,opts) => {
    assert.ok(target.startsWith('https://api.github.com/repos/'+repo))
    assert.equal(opts.redirect,'manual')
    history.push(opts.method)
    if (opts.method === 'GET') return Response.json({full_name:repo,private:true})
    const body = JSON.parse(opts.body)
    if (opts.method === 'PUT') {
      assert.equal(body.content,image)
      const field = history.length===2 ? 'selection' : 'result'
      assert.ok(target.endsWith('/'+field+'.png'))
      return Response.json({content:{html_url:'https://example.invalid/'+field}})
    }
    assert.ok(target.endsWith('/issues'))
    assert.match(body.body,/!\[selection\].*\n\n!\[result\]/)
    return Response.json({number:42})
  })
  const response = await worker.fetch(post(),settings)
  assert.equal(response.status,200)
  assert.deepEqual(await response.json(),{number:42})
  assert.deepEqual(history,['GET','PUT','PUT','POST'])
})

test('a failed write never creates an issue or retries the upload', async t => {
  const stub = t.mock.method(globalThis,'fetch',async (target,{method}) =>
    method==='GET' ? Response.json({full_name:repo,private:true}) : new Response(null,{status:503}))
  const response = await worker.fetch(post(),settings)
  assert.equal(response.status,502)
  assert.deepEqual(await response.json(),{stage:'image',githubStatus:503})
  assert.equal(stub.mock.callCount(),2)
})
