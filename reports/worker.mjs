const repo = 'Mashir0ch/PoligonLoot-Reports'
const fail = status => new Response(null,{status})

async function github(token, path, method='GET', payload) {
  const stage = path === '' ? 'repository' : path === '/issues' ? 'issue' : 'image'
  try {
    const response = await fetch('https://api.github.com/repos/'+repo+path, {
      method, redirect:'manual',
      headers:{Authorization:'Bearer '+token,'User-Agent':'PoligonLoot','Content-Type':'application/json'},
      body: payload && JSON.stringify(payload)
    })
    if (!response.ok) {
      const error = new Error('GitHub rejected request')
      error.githubStatus = response.status
      throw error
    }
    return await response.json()
  } catch (error) {
    error.stage = stage
    throw error
  }
}

function validImage(data) {
  if (typeof data !== 'string' || data.length > 2000000 || !data.startsWith('iVBORw0KGgo')) return false
  const bytes = atob(data)
  if (bytes.length < 45 || bytes.slice(12,16) !== 'IHDR') return false
  const size = new DataView(Uint8Array.from(bytes.slice(16,24), c=>c.charCodeAt(0)).buffer)
  return [size.getUint32(0),size.getUint32(4)].every(n=>n>0 && n<=8192)
}

export default {
  async fetch(request,env) {
    if(request.method!=='POST' || new URL(request.url).pathname!=='/report') return fail(404)
    if(!env.GITHUB_TOKEN) return fail(503)
    if(!(await env.LIMIT.limit({key:request.headers.get('CF-Connecting-IP') || 'unknown'})).success) return fail(429)
    const length = Number(request.headers.get('Content-Length'))
    if(!(length>0 && length<=4100000)) return fail(413)
    let data
    try {
      data = await request.json()
      if(!/^\d{1,3}\.\d{1,3}$/.test(data.version) ||
         !validImage(data.selection) || !validImage(data.result)) return fail(400)
    } catch { return fail(400) }
    try {
      const token = env.GITHUB_TOKEN.trim()
      if (!/^[A-Za-z0-9_]+$/.test(token)) return Response.json({stage:'token',githubStatus:null},{status:503})
      const info = await github(token,'')
      if(info.private!==true || info.full_name!==repo) return fail(403)
      const id = crypto.randomUUID()
      const date = new Date().toISOString()
      const lines = [date]
      for(const field of ['selection','result']) {
        const path = 'reports/'+id+'/'+field+'.png'
        const upload = await github(token,'/contents/'+path,'PUT',{
          message:'Report '+id,content:data[field]
        })
        lines.push('!['+field+']('+upload.content.html_url+'?raw=true)')
      }
      const issue = await github(token,'/issues','POST',{
        title:'PoligonLoot '+data.version+' · '+date,body:lines.join('\n\n')
      })
      return Response.json({number:issue.number})
    } catch (error) {
      return Response.json({
        stage:error.stage || 'request',
        githubStatus:error.githubStatus || null
      },{status:502})
    }
  }
}
