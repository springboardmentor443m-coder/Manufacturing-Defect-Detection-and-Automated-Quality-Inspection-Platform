"""Local Chrome UI smoke test. Uses an installed Chrome, no browser download.

Run from backend/: python -m app.browser_smoke
"""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import Request, urlopen
from websockets.sync.client import connect


def port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        return sock.getsockname()[1]


def http(url, data=None):
    request=Request(url, data=json.dumps(data).encode() if data is not None else None,
                    headers={'Content-Type':'application/json'} if data is not None else {})
    with urlopen(request,timeout=5) as response:
        return json.load(response)


class Browser:
    def __init__(self, websocket):
        self.ws=connect(websocket,origin='http://localhost',legacy=True)
        self.next_id=0
        self.errors=[]
    def call(self, method, params=None):
        self.next_id+=1
        ident=self.next_id
        self.ws.send(json.dumps({'id':ident,'method':method,'params':params or {}}))
        while True:
            message=json.loads(self.ws.recv(timeout=15))
            if message.get('method') in ('Runtime.exceptionThrown','Log.entryAdded'):
                self.errors.append(message)
            if message.get('id')==ident:
                if 'error' in message: raise RuntimeError(message['error'])
                return message.get('result',{})
    def js(self, expression):
        result=self.call('Runtime.evaluate',{'expression':expression,'returnByValue':True,'awaitPromise':True})
        if 'exceptionDetails' in result: raise RuntimeError(result['exceptionDetails'])
        return result.get('result',{}).get('value')
    def until(self, text, seconds=12):
        deadline=time.time()+seconds
        while time.time()<deadline:
            if text in (self.js('document.body.innerText') or ''): return
            time.sleep(.2)
        raise AssertionError(f'UI did not show {text!r}; body={(self.js("document.body.innerText") or "")[:500]!r}')
    def click(self, text):
        found=self.js("(()=>{let b=[...document.querySelectorAll('button')].find(x=>x.textContent.trim().startsWith("+json.dumps(text)+"));if(b){b.click();return true}return false})()")
        if not found: raise AssertionError(f'Button missing: {text}; buttons={self.js("[...document.querySelectorAll(\'button\')].map(x=>x.textContent.trim())")!r}')


def main():
    chrome=Path(r'C:\Program Files\Google\Chrome\Application\chrome.exe')
    if not chrome.exists(): raise RuntimeError('Chrome is not installed at the expected path.')
    with tempfile.TemporaryDirectory() as directory:
        env=os.environ.copy()
        env['VISION_DATA']=str(Path(directory)/'data')
        env['SUPERVISOR_EMAIL']='supervisor@example.test'
        env['SUPERVISOR_PASSWORD']='SupervisorTest99!'
        env.pop('DATABASE_URL',None)
        env.pop('PGHOST',None)
        api_port,debug_port=port(),port()
        base=f'http://127.0.0.1:{api_port}'
        server=subprocess.Popen([sys.executable,'-m','uvicorn','app.main:app','--host','127.0.0.1','--port',str(api_port)],
                                env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        browser=None
        try:
            for _ in range(80):
                try:
                    if http(base+'/api/health')['status']=='ok': break
                except Exception: time.sleep(.15)
            else: raise RuntimeError('Local server did not start.')
            session=http(base+'/api/register',{'name':'Browser Tester','email':'browser@example.test','password':'TemporaryTest99!'})
            browser=subprocess.Popen([str(chrome),'--headless=new','--disable-gpu','--no-first-run','--no-default-browser-check',
                                      '--remote-allow-origins=*',f'--remote-debugging-port={debug_port}',
                                      f'--user-data-dir={Path(directory)/"chrome"}',base],
                                     stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            for _ in range(80):
                try:
                    pages=http(f'http://127.0.0.1:{debug_port}/json')
                    page=next(p for p in pages if p.get('type')=='page')
                    break
                except Exception: time.sleep(.15)
            else: raise RuntimeError('Headless Chrome did not start.')
            ui=Browser(page['webSocketDebuggerUrl'])
            ui.call('Runtime.enable')
            ui.call('Page.enable')
            ui.until('Welcome back')
            def form(email,password,name=None):
                values={'email':email,'password':password}
                if name is not None: values['name']=name
                for key,value in values.items():
                    ui.js("(()=>{let e=document.querySelector('input[name="+json.dumps(key)+"]');let s=Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set;s.call(e,"+json.dumps(value)+");e.dispatchEvent(new Event('input',{bubbles:true}));return true})()")
                ui.js('document.querySelector(".auth form").requestSubmit()')
            form('browser@example.test','TemporaryTest99!')
            ui.until('New inspection')
            ui.click('New inspection')
            ui.until('Camera simulation')
            ui.click('Crack pattern')
            ui.until('Inspection results')
            ui.click('Inspection history')
            ui.until('Inspection history')
            ui.click('Analytics')
            ui.until('Quality analytics')
            ui.click('Reports')
            ui.until('Quality reports')
            ui.click('Download CSV')
            ui.click('Model management')
            ui.until('Inspection models')
            ui.call('Emulation.setDeviceMetricsOverride',{'width':390,'height':844,'deviceScaleFactor':1,'mobile':True})
            ui.until('Inspection models')
            ui.call('Emulation.clearDeviceMetricsOverride')
            ui.js("document.querySelector('button[title=\"Sign out\"]').click()")
            ui.until('Welcome back')
            ui.click('Create account')
            ui.until('Register as a quality engineer')
            form('second@example.test','TemporaryTest99!','Second Tester')
            ui.until('New inspection')
            ui.js("document.querySelector('button[title=\"Sign out\"]').click()")
            ui.until('Welcome back')
            form('supervisor@example.test','SupervisorTest99!')
            ui.until('Team management')
            ui.click('Team management')
            ui.until('Team members')
            ui.click('Inspection history')
            ui.until('Inspection history')
            print(json.dumps({'ui':'passed','flows':['login form','registration form','logout','new inspection','synthetic defect','history','analytics','reports','CSV button','models','mobile viewport','supervisor team'],
                              'runtime_errors':len(ui.errors)},indent=2))
            if ui.errors: raise AssertionError('Browser console/runtime errors occurred.')
            try: ui.call('Browser.close')
            except Exception: pass
            ui.ws.close()
        finally:
            if browser:
                browser.terminate()
                try: browser.wait(timeout=5)
                except subprocess.TimeoutExpired: browser.kill()
                time.sleep(1)
            server.terminate()
            try: server.wait(timeout=5)
            except subprocess.TimeoutExpired: server.kill()


if __name__=='__main__': main()
