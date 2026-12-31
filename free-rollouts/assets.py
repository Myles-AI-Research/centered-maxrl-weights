"""Verify pinned local inputs. Optional explicit fetch into a user-supplied cache."""
import argparse,hashlib,os,shutil,urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory
G='https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/'
Q='https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/'
FILES=[
 ('train.jsonl',G,'17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465'),
 ('test.jsonl',G,'3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14'),
 ('tokenizer.json',Q,'c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539'),
 ('config.json',Q,'98d2ff8cc47488d08a2b0b3acf4eb99ef210779b42bd48605f6b8e36acdbf670'),
 ('model.safetensors',Q,'dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee')]
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--fetch',action='store_true')
    parser.add_argument('--weights',action='store_true')
    a=parser.parse_args()
    root=Path(os.environ['MAXRL_ASSETS'])
    if a.fetch:root.mkdir(parents=True,exist_ok=True)
    for n,u,h in FILES if a.weights else FILES[:3]:
        target=Path(os.environ.get('MAXRL_TOKENIZER',root/n)) if n=='tokenizer.json' else root/n
        if not target.exists() and a.fetch and target==root/n:
            with TemporaryDirectory(dir=root) as d:
                tmp=Path(d)/n
                with urllib.request.urlopen(u+n,timeout=300) as src,tmp.open('xb') as fp:
                    shutil.copyfileobj(src,fp)
                if digest(tmp)!=h:raise ValueError(n)
                if target.exists():raise FileExistsError(target)
                tmp.rename(target)
        if digest(target)!=h:raise ValueError(n)
        print(h,n)
if __name__=='__main__':main()
