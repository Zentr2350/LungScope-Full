import ast,sys,json,hashlib,subprocess
from pathlib import Path
import torch
from torch import nn,Tensor
root=Path(sys.argv[1] if len(sys.argv)>1 else 'outputs/LungScope');repo=Path(sys.argv[2] if len(sys.argv)>2 else 'work/training_repository')
sys.path.insert(0,str(root.resolve()))
from lungscope.inference.engine import Engine
torch.manual_seed(42);torch.set_num_threads(4)
engine=Engine('cpu');engine.load()
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def definitions(filename,names):
 tree=ast.parse((repo/filename).read_text('utf-8-sig'))
 defs=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
 ns={'torch':torch,'nn':nn,'Tensor':Tensor}
 exec(compile(ast.Module(body=defs,type_ignores=[]),filename,'exec'),ns)
 return ns
ns=definitions('модель_с_обучением.py',{'conv3x3','conv1x1','layer','layers','BasicBlock','ResNet'})
m=ns['ResNet'](in_channels=1)
check=torch.load(root/'models/checkpoint_248.pt',map_location='cpu',weights_only=True)
m.load_state_dict(check['model'],strict=True);m.eval()
x=torch.linspace(0,1,240*240).reshape(1,1,240,240)
with torch.inference_mode():delta=(m(x)-engine.classifier(x)).abs().max().item()
assert delta==0
result={'commit':(subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip() if (repo/'.git').exists() else json.loads((repo/'проверка_совместимости.json').read_text('utf8'))['commit']),'classifier':{'strict_load':True,'max_abs_difference':delta,'parameters':sum(p.numel() for p in m.parameters()),'trainer':dict(check['trainer']),'batch_size_in_script':128,'split_in_training_script':[.99,.01],'split_in_normalization_script':[.8,.2],'epoch_length_if_27000':(26730+127)//128},'segmentation':{},'files':{p.name:sha(p) for p in repo.iterdir() if p.is_file()},'weights':{p.name:sha(p) for p in (root/'models').glob('*.pt')}}
for filename,name,target in [('unet train+eval.py','lung_eval',engine.lung_model),('unet_masks.py','lungs',engine.lung_model),('unet_covid.py','lesions',engine.lesion_model)]:
 ns=definitions(filename,{'UNet','conv_block'})
 m=ns['UNet']();m.load_state_dict(target.state_dict(),strict=True);m.eval()
 x=torch.linspace(0,1,256*256).reshape(1,1,256,256)
 with torch.inference_mode():delta=(m(x)-target(x)).abs().max().item()
 assert delta==0
 result['segmentation'][name]={'strict_load':True,'max_abs_difference':delta,'parameters':sum(p.numel() for p in m.parameters())}
out=Path(sys.argv[3] if len(sys.argv)>3 else 'outputs/РПЗ_по_репозиторию/Репозиторий_обучения');out.mkdir(parents=True,exist_ok=True)
(out/'проверка_совместимости.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
print(json.dumps({k:v for k,v in result.items() if k not in ['files','weights']},ensure_ascii=False))

