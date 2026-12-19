"""Run the training and scoring pipeline in a fresh job directory, in dependency order."""
import argparse,os,hashlib,json,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'project_release.zip')
    p.add_argument('--output',type=Path,default=ROOT/'run')
    p.add_argument('--resume',action='store_true',help='Continue a job from its own completed stages.')
    p.add_argument('--check',action='store_true',help='Test the data and split logic without training.')
    p.add_argument('--plan',action='store_true',help='Print ordered tasks and exit.')
    return p.parse_args()
steps=[
    'check_data.py','lexical.py','dense.py split',
    'joint.py split train','candidates.py split','features.py split','rank.py split',
    'joint.py split score 64','blind.py','candidates.py blind','features.py blind',
    'rank.py blind','joint.py blind score 64','calibrate.py tune',
    'calibrate.py split','calibrate.py blind','late.py split','blend.py dev','audit.py',
    'dense.py full','joint.py full train','candidates.py full','features.py full',
    'rank.py full','joint.py full score 64','export.py',
    'late.py full','blend.py full','extra_lex.py',
    'extra_dense.py folda','candidates.py folda','features.py folda',
    'extra_dense.py foldb','candidates.py foldb','features.py foldb',
    'rank_all.py','finalize.py','check_data.py 2022320074_final.csv','snapshot.py',
    'v2_hard.py split','v2_context.py split blind folda foldb full',
    'v2_words.py split blind folda foldb full','v2_rank.py dev','v2_pair.py split',
    'v2_meta.py tune','v2_meta.py audit','v2_content.py dev','v2_strength.py split blind',
    'v2_correct.py tune','v2_correct.py audit','v2_rank.py full','v2_hard.py full',
    'v2_pair.py full','v2_content.py full','v2_final.py','check_data.py v2/2022320074_final.csv',
    'v3_hub.py dev hold blind full','v3_energy.py','v3_reviews.py split','v3_adjust.py',
    'v3_prior.py','v3_balance.py','v3_reviews.py full','v3_final.py','check_data.py v3/2022320074_final.csv',
    'v4_rr.py split','v4_detail.py split','v4_score.py rr detail',
    'v4_history.py split','v4_aux.py','v4_format.py split','v4_style.py',
    'v4_mix.py','v4_lang.py split full','v4_refit.py','v4_rr.py full',
    'v4_history.py full','v4_format.py full','v4_detail.py full','v4_final.py',
    'check_data.py v4/2022320074_final.csv']
def main():
    a=arguments()
    if a.plan:
        print('\n'.join(steps));return
    data=a.data.resolve();out=a.output.resolve()
    if not data.is_file():
        raise SystemExit('Supply the original project_release.zip with --data')
    env=os.environ.copy()
    env.update(RELEASE=str(data),PYTHONHASHSEED='42',HF_HUB_DISABLE_TELEMETRY='1')
    if a.check:
        subprocess.run([sys.executable,str(ROOT/'check_data.py')],env=env,check=True)
        return
    if out==ROOT or (out.exists() and any(out.iterdir()) and not a.resume):
        raise SystemExit('Choose a fresh --output directory or resume an existing job with --resume.')
    if shutil.which('g++') is None:raise SystemExit('A C++17 compiler with OpenMP is required.')
    out.mkdir(parents=True,exist_ok=True)
    paths=sorted(list(ROOT.glob('*.py'))+list(ROOT.glob('*.cpp')))
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    manifest=out/'sources.json'
    if a.resume:
        if not manifest.is_file() or json.loads(manifest.read_text())!=hashes:raise SystemExit('Source versions differ. Start with a new --output directory.')
        subprocess.run([sys.executable,str(ROOT/'check_data.py')],env=env,check=True)
    for p in paths:shutil.copy2(p,out/p.name)
    manifest.write_text(json.dumps(hashes,indent=2))
    elapsed=time.monotonic()
    for j,cmd in enumerate(steps,1):
        ok=out/('.done-%02d'%j)
        if a.resume and ok.exists():continue
        print(f'[{j}/{len(steps)}] {cmd}',flush=True)
        with (out/'training.log').open('a',encoding='utf-8') as f:
            with subprocess.Popen([sys.executable,'-u',*cmd.split()],cwd=out,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
                for line in proc.stdout:
                    f.write(line);f.flush();print(line,end='',flush=True)
            if proc.returncode!=0:raise SystemExit(f'Failed at {cmd}. See {out}/training.log')
        ok.write_text(cmd)
    print('CSV:',out/'v4'/'2022320074_final.csv','elapsed seconds',round(time.monotonic()-elapsed))
if __name__=='__main__':main()
