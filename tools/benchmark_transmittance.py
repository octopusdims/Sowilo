#!/usr/bin/env python3
"""Compare volume shadow estimators on the Sowilo-scene volume suite.

Run validate, pilot, reference and measure into one new output directory using
one Release binary. Analysis may also reuse references from another directory.
Measurements disable native validation and retain every
submission, executable/input hash and optional NVIDIA telemetry sample.
"""
from pathlib import Path
import argparse, hashlib, json, os, platform, re, statistics, subprocess, time, threading, zipfile

EXE = BASELINE = SCENES = None
BACKEND = 'vulkan'
CONFIG = {'smoke-plume': (256,256,5), 'teapot-cloud': (320,180,50), 'bunny-cloud': (320,180,50)}
VALIDATION_ENV = {
    'vulkan': ('RUNES_VULKAN_VALIDATION', 'VK_LAYER_VALIDATE_SYNC'),
    'metal': ('MTL_DEBUG_LAYER', 'MTL_SHADER_VALIDATION',
              'MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING',
              'MTL_SHADER_VALIDATION_REPORT_TO_STDERR',
              'MTL_SHADER_VALIDATION_ABORT_ON_FAULT'),
}

def add_backend_argument(parser):
    parser.add_argument('--backend', choices=('vulkan', 'metal'), default='vulkan',
                        help='Native backend (default: vulkan; use metal on macOS)')

def run_environment(backend, validation=False):
    env = os.environ.copy()
    for names in VALIDATION_ENV.values():
        for name in names:
            env.pop(name, None)
    env['SOWILO_NO_PROGRESS'] = '1'
    if validation:
        env.update(dict.fromkeys(VALIDATION_ENV[backend], '1'))
    return env

def check_native_result(metadata, log, backend):
    if metadata['backend'] != backend:
        raise RuntimeError('Result backend does not match requested ' + backend)
    if re.search(
            r'Vulkan validation error:|SYNC-HAZARD|Shader Validation (?:Error|error)|'
            r'AGX:.*(?:Error|error)|\bvalidate\w*:.*failed assertion', log):
        raise RuntimeError('Native validation failure')

def check_render_result(metadata, log, backend):
    check_native_result(metadata, log, backend)
    if metadata['numerics']['failed_pixels']:
        raise RuntimeError('Numerical validation failure')

def check_provenance(folder):
    record = json.loads((folder/'provenance.json').read_text())
    # Older benchmark archives implicitly used Vulkan.
    if record['binary_sha256'] != sha(EXE) or record.get('backend', 'vulkan') != BACKEND:
        raise RuntimeError('Renderer or backend changed; use a new output directory.')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda: f.read(1024*1024), b''): h.update(data)
    return h.hexdigest()

def prepare(folder):
    folder.mkdir(parents=True, exist_ok=True)
    records={}
    for scene in CONFIG:
        original=SCENES/scene/'scene.json'
        data=json.loads(original.read_text())
        files=[original]
        def absolute(item):
            if isinstance(item,dict):
                for key,value in item.items():
                    if key=='filename':
                        path=(original.parent/value).resolve(); item[key]=str(path); files.append(path)
                    else: absolute(value)
            elif isinstance(item,list):
                for v in item: absolute(v)
        absolute(data)
        data['film'].pop('max_component',None)
        dest=folder/(scene+'.json'); dest.write_text(json.dumps(data,indent=2))
        records[scene]={'source':str(original),'prepared':str(dest),
                       'changes':'Absolute asset paths; disable Film sample clamp for estimator comparison.',
                       'inputs':{str(p):sha(p) for p in files},'prepared_sha256':sha(dest)}
    (folder/'inputs.json').write_text(json.dumps(records,indent=2))

def provenance(folder):
    root=Path(__file__).resolve().parents[1]
    def git(path,*args):
        return subprocess.check_output(['git','-C',str(path),*args],text=True).strip()
    record={'platform':platform.platform(),'backend':BACKEND,'renderer':str(EXE),'binary_sha256':sha(EXE),
            'version':subprocess.check_output([str(EXE),'--version'],text=True).strip(),
            'scene_revision':git(SCENES.parent,'rev-parse','HEAD'),
            'scene_status':git(SCENES.parent,'status','--porcelain'),
            'submodules':git(root,'submodule','status','--recursive'),'sources':{}}
    record['runtime_dll_sha256']={p.name:sha(p) for p in EXE.parent.glob('*.dll')}
    if BASELINE:
        record['baseline']={'renderer':str(BASELINE),'binary_sha256':sha(BASELINE),
                            'version':subprocess.check_output([str(BASELINE),'--version'],text=True).strip()}
    cache=EXE.parent/'CMakeCache.txt'
    if cache.exists():
        record['build_cache_sha256']=sha(cache)
        record['build_configuration']=[line for line in cache.read_text().splitlines()
                                       if re.match(r'(CMAKE_BUILD_TYPE|CMAKE_CXX_COMPILER|SOWILO_|RUNES_)[^=]*=',line)]
        compiler=next((line.split('=',1)[1] for line in record['build_configuration']
                       if line.startswith('CMAKE_CXX_COMPILER:')),None)
        if compiler:
            record['compiler_version']=subprocess.check_output([compiler,'--version'],text=True)
    for name,path in [('Sowilo',root),('Runes',root/'src/runes')]:
        hashes={}
        files=subprocess.check_output(['git','-C',str(path),'ls-files','-z','--cached','--others','--exclude-standard']).decode().split('\0')
        with zipfile.ZipFile(folder/(name+'-source.zip'),'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
            for relative in sorted(set(files)):
                file=path/relative
                if not relative or not file.is_file(): continue
                hashes[relative]=sha(file); archive.write(file,relative)
        record['sources'][name]={'revision':git(path,'rev-parse','HEAD'),'status':git(path,'status','--porcelain'),
                                 'file_sha256':hashes,'archive_sha256':sha(folder/(name+'-source.zip'))}
        (folder/(name+'-source.diff')).write_text(git(path,'diff','HEAD','--binary'))
    record['device_info']=subprocess.check_output([str(EXE),'--device-info','--backend',BACKEND],text=True)
    (folder/'provenance.json').write_text(json.dumps(record,indent=2))

def render(folder, scene, mode, spp, seed, label, validation=False):
    dest=folder/label; dest.mkdir(parents=True,exist_ok=True)
    exe=BASELINE if mode=='old-rrt' else EXE
    width,height,depth=CONFIG[scene]
    cmd=[str(exe),str(folder/(scene+'.json')),'--backend',BACKEND,'--size',str(width),str(height),
         '--depth',str(depth),'--spp',str(spp),'--seed',str(seed),'--sampler','independent',
         '--film','exr','--path',str(dest),'--out','image','--log',str(dest/'render.log'),'--time']
    if mode!='old-rrt': cmd+=['--transmittance',mode]
    record=dest/'record.json'
    if validation: cmd+=['--validate-numerics']
    if record.exists():
        saved=json.loads(record.read_text())
        if (saved['command']!=cmd or saved['binary_sha256']!=sha(exe) or
            saved['input_sha256']!=sha(folder/(scene+'.json')) or saved['image_sha256']!=sha(dest/'image.exr')):
            raise RuntimeError('Existing run has different settings or binary: '+str(dest))
        return saved
    env=run_environment(BACKEND, validation)
    print(label, 'starting', flush=True)
    telemetry=[]; stop=threading.Event()
    def monitor():
        while not stop.is_set():
            try:
                query=subprocess.run(['nvidia-smi','--query-gpu=timestamp,name,driver_version,pstate,temperature.gpu,clocks.gr,clocks.mem,power.draw,utilization.gpu',
                                      '--format=csv,noheader'],capture_output=True,text=True,timeout=3)
                telemetry.append({'time':time.time(),'csv':query.stdout.strip(),'error':query.stderr.strip()})
            except (OSError,subprocess.TimeoutExpired) as e:
                telemetry.append({'time':time.time(),'unavailable':str(e)})
            stop.wait(1)
    monitor_thread=threading.Thread(target=monitor,daemon=True) if BACKEND=='vulkan' else None
    if monitor_thread: monitor_thread.start()
    else: telemetry.append({'unavailable':'NVIDIA telemetry is not collected for Metal.'})
    start=time.perf_counter()
    try:
        with (dest/'console.log').open('w') as log:
            subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        wall=time.perf_counter()-start
    finally:
        stop.set()
        if monitor_thread: monitor_thread.join()
        (dest/'telemetry.json').write_text(json.dumps(telemetry,indent=2))
    meta=json.loads((dest/'image.json').read_text())
    check_render_result(meta, (dest/'console.log').read_text(), BACKEND)
    submissions=meta['timing']['submissions']
    warmup=max(8,spp//4)
    steady=[s for s in submissions if s['first_sample']>=warmup]
    def timing(scope, values):
        ms=[s[scope]/s['sample_count'] for s in values]
        if not ms: return None
        deciles=statistics.quantiles(ms,n=10,method='inclusive') if len(ms)>1 else ms*9
        return {'median_ms_per_spp':statistics.median(ms),'mean_ms_per_spp':statistics.mean(ms),
                'p10_ms_per_spp':deciles[0],'p90_ms_per_spp':deciles[-1],
                'min_ms_per_spp':min(ms),'max_ms_per_spp':max(ms),
                'weighted_ms_per_spp':sum(s[scope] for s in values)/sum(s['sample_count'] for s in values)}
    result={'scene':scene,'mode':mode,'spp':spp,'seed':seed,'command':cmd,'wall_s':wall,
            'binary_sha256':sha(exe),'version':subprocess.check_output([str(exe),'--version'],text=True).strip(),
            'input_sha256':sha(folder/(scene+'.json')),'image_sha256':sha(dest/'image.exr'),
            'validation':validation,'warmup_spp':warmup,'metadata':meta,
            'process_environment':{k:env.get(k) for k in (*VALIDATION_ENV['vulkan'],*VALIDATION_ENV['metal'],'VK_LAYER_PATH','VK_ICD_FILENAMES','SOWILO_NO_PROGRESS')},
            'power_conditions':'Power/thermal conditions uncontrolled; telemetry availability recorded in telemetry.json. Driver caches not cleared.',
            'sampling_cpu_ms':sum(s['cpu_ms'] for s in submissions),
            'sampling_gpu_ms':sum(s['gpu_ms'] for s in submissions),
            'steady_cpu':timing('cpu_ms',steady),'steady_gpu':timing('gpu_ms',steady)}
    record.write_text(json.dumps(result,indent=2))
    print(label,round(wall,2),'s wall,',round(result['sampling_gpu_ms']/1000,3),'s sampling GPU',flush=True)
    return result

def main():
    global EXE, BASELINE, SCENES, BACKEND
    parser=argparse.ArgumentParser(description=__doc__)
    add_backend_argument(parser)
    parser.add_argument('phase',choices=['pilot','validate','measure','reference'])
    parser.add_argument('--renderer',type=Path,required=True)
    parser.add_argument('--scene-root',type=Path,required=True,help='Sowilo-scene repository root')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--baseline',type=Path,help='Optional original midpoint-RRT renderer')
    parser.add_argument('--reference-spp',type=int,default=2048)
    parser.add_argument('--target-spp',type=int,default=128)
    args=parser.parse_args(); folder=args.output.resolve()
    BACKEND=args.backend
    EXE=args.renderer.resolve(); BASELINE=args.baseline.resolve() if args.baseline else None
    SCENES=args.scene_root.resolve()/'scenes'
    modes=['dt','rt','rrt']+(['old-rrt'] if BASELINE else [])
    if args.target_spp<16 or args.reference_spp<16: parser.error('sample counts must be at least 16')
    if not (folder/'inputs.json').exists(): prepare(folder)
    if not (folder/'provenance.json').exists(): provenance(folder)
    check_provenance(folder)
    for entry in json.loads((folder/'inputs.json').read_text()).values():
        if sha(entry['prepared'])!=entry['prepared_sha256']:
            parser.error('Prepared scene changed: '+entry['prepared'])
        for filename,digest in entry['inputs'].items():
            if sha(filename)!=digest: parser.error('Scene asset changed: '+filename)
    if args.phase=='validate':
        for scene in CONFIG:
            for mode in ('dt','rt','rrt'):
                render(folder,scene,mode,16,71,f'validate-{scene}-{mode}',True)
    elif args.phase=='pilot':
        for scene in CONFIG:
            for mode in modes:
                render(folder,scene,mode,64,101,f'pilot-{scene}-{mode}')
    elif args.phase=='reference':
        for scene in CONFIG:
            for mode,seed in [('rt',19073),('rrt',29077)]:
                render(folder,scene,mode,args.reference_spp,seed,f'reference-{scene}-{mode}')
    else:
        budgets={}
        for scene in CONFIG:
            base=json.loads((folder/f'pilot-{scene}-rrt/record.json').read_text())['steady_gpu']['weighted_ms_per_spp']
            budgets[scene]={}
            for mode in modes:
                cost=json.loads((folder/f'pilot-{scene}-{mode}/record.json').read_text())['steady_gpu']['weighted_ms_per_spp']
                budgets[scene][mode]=max(16,round(args.target_spp*base/cost))
        (folder/'budgets.json').write_text(json.dumps(budgets,indent=2))
        for repeat,seed in enumerate((7,19,43)):
            scenes=list(CONFIG)
            if repeat%2: scenes.reverse()
            order=modes[repeat:]+modes[:repeat]
            for scene in scenes:
                for mode in order:
                    render(folder,scene,mode,budgets[scene][mode],seed,f'equal-time-{scene}-{mode}-seed{seed}')

if __name__=='__main__': main()
