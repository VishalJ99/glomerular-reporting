"""Generate geometric colour blocks, never tissue, for offline payload checks."""
import argparse,json
from pathlib import Path
from PIL import Image,ImageDraw

def create(directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    crops={}
    for stain,colour in [('HE',(210,160,190)),('PAS',(160,80,150)),('Jones',(100,100,100))]:
        crops[stain]=[]
        for index in range(3):
            name=f'{stain}_{index}.png';image=Image.new('RGB',(448,448),'white');draw=ImageDraw.Draw(image);draw.rectangle((50+index,50,250,250),fill=colour);image.save(directory/name)
            crops[stain].append({'file':name,'slide':f'synthetic-{stain}-{index%2}'})
    (directory/'input.json').write_text(json.dumps({'synthetic':True,'crops':crops},indent=2)+'\n')
    (directory/'keys.json').write_text(json.dumps(['Global glomerulosclerosis'])+'\n')
    (directory/'direct_replay.json').write_text(json.dumps(['Synthetic geometric image; no clinical finding.']*3)+'\n')
    payload={'reason':'Synthetic response for testing only.','present':True,'probability':0.8,'amount_bin':'Few','affected_pct_est':12.5,'evidence_crops':[]}
    (directory/'ontology_replay.json').write_text(json.dumps([json.dumps(payload)]*3)+'\n')
    return directory/'input.json'

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path);args=parser.parse_args();create(args.directory)
