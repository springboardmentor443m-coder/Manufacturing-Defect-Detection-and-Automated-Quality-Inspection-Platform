"""Small local inspection concurrency check using an isolated temporary database.

Run from backend/: python -m app.load_test
"""
import concurrent.futures
import json
import os
import tempfile
import threading
import time


def memory_bytes():
    if os.name != 'nt':
        return None
    import ctypes
    from ctypes import wintypes
    class ProcessMemoryCounters(ctypes.Structure):
        _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD),
                 ('PeakWorkingSetSize',ctypes.c_size_t),('WorkingSetSize',ctypes.c_size_t),
                 ('QuotaPeakPagedPoolUsage',ctypes.c_size_t),('QuotaPagedPoolUsage',ctypes.c_size_t),
                 ('QuotaPeakNonPagedPoolUsage',ctypes.c_size_t),('QuotaNonPagedPoolUsage',ctypes.c_size_t),
                 ('PagefileUsage',ctypes.c_size_t),('PeakPagefileUsage',ctypes.c_size_t)]
    counters=ProcessMemoryCounters()
    counters.cb=ctypes.sizeof(counters)
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    psapi=ctypes.WinDLL('psapi',use_last_error=True)
    kernel.GetCurrentProcess.restype=wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(ProcessMemoryCounters),wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype=wintypes.BOOL
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(counters),counters.cb):
        return None
    return int(counters.WorkingSetSize)


def main():
    with tempfile.TemporaryDirectory() as directory:
        os.environ['VISION_DATA']=directory
        os.environ.pop('DATABASE_URL',None)
        os.environ.pop('PGHOST',None)
        from fastapi.testclient import TestClient
        from .db import db,run
        from .main import app
        from .model import demo_image,jpeg
        payload=jpeg(demo_image('scratch',seed=999))
        outcomes=[]
        with TestClient(app) as client:
            created=client.post('/api/register',json={'name':'Load Tester','email':'load@example.test','password':'TemporaryTest99!'})
            if created.status_code!=201: raise RuntimeError(created.text)
            auth={'Authorization':'Bearer '+created.json()['token']}
            all_ids=[]
            for concurrency in (1,2,5):
                barrier=threading.Barrier(concurrency)
                def inspect(_):
                    barrier.wait(timeout=20)
                    started=time.perf_counter()
                    response=client.post('/api/inspect',headers=auth,data={'category':'demo-metal'},
                        files=[('files',('scratch.jpg',payload,'image/jpeg'))])
                    elapsed=(time.perf_counter()-started)*1000
                    return response,elapsed
                start=time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                    results=list(pool.map(inspect,range(concurrency)))
                ids=[response.json()['results'][0]['id'] for response,_ in results if response.status_code==200 and len(response.json()['results'])==1]
                all_ids.extend(ids)
                failures=concurrency-len(ids)
                with db() as conn:
                    saved=run(conn,'SELECT COUNT(*) AS n FROM inspections').fetchone()['n']
                    images=run(conn,'SELECT COUNT(*) AS n FROM inspection_images').fetchone()['n']
                if saved!=len(all_ids) or images!=4*len(all_ids) or len(set(all_ids))!=len(all_ids):
                    raise AssertionError('Concurrent inspection data is inconsistent.')
                if any(client.get('/api/inspections/'+ident+'/image/marked',headers=auth).status_code!=200 for ident in ids):
                    raise AssertionError('A saved image could not be retrieved.')
                outcomes.append({'concurrency':concurrency,'requests':concurrency,'succeeded':len(ids),'failed':failures,
                                 'error_rate':failures/concurrency,'mean_response_ms':round(sum(ms for _,ms in results)/concurrency,1),
                                 'wall_time_ms':round((time.perf_counter()-start)*1000,1),'saved_inspections':saved,
                                 'saved_images':images,'working_set_mb':round(memory_bytes()/1048576,1) if memory_bytes() is not None else None})
        # Re-enter the application lifecycle against the same temporary database.
        with TestClient(app) as restarted:
            if len(restarted.get('/api/inspections',headers=auth).json())!=len(all_ids):
                raise AssertionError('Inspection history did not survive application restart.')
            if restarted.get('/api/inspections/'+all_ids[0]+'/image/original',headers=auth).status_code!=200:
                raise AssertionError('Saved image did not survive application restart.')
        print(json.dumps({'environment':'FastAPI TestClient, temporary SQLite database, synthetic scratch image',
                          'restart_persistence':'passed','results':outcomes},indent=2))


if __name__=='__main__': main()
