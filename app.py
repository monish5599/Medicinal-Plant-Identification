import argparse,json,uuid
from pathlib import Path
import tensorflow as tf
from flask import Flask,render_template,request,send_from_directory
from PIL import Image
import numpy as np
p=argparse.ArgumentParser(); p.add_argument('--model',choices=['cnn','resnet','vgg'],default='cnn'); a=p.parse_args()
root=Path(__file__).resolve().parent
model=tf.keras.models.load_model(root/f'{a.model}.keras')
names=json.loads((root/f'{a.model}_labels.json').read_text())
app=Flask(__name__); app.config['MAX_CONTENT_LENGTH']=10*1024*1024
uploads=root/'uploads'; uploads.mkdir(exist_ok=True)
@app.route('/')
def home(): return render_template('home.html')
@app.route('/classify',methods=['GET','POST'])
def classify():
    if request.method=='GET': return home()
    try:
        img=Image.open(request.files['image'].stream).convert('RGB')
        filename=uuid.uuid4().hex+'.jpg'; img.save(uploads/filename)
        x=np.asarray(img.resize((150,150)),dtype=np.float32)[None,...]
        probs=model.predict(x,verbose=0)[0]; idx=int(np.argmax(probs))
        return render_template('classify.html',image_file_name=filename,label=names[idx].replace('_',' '),prob=round(float(probs[idx])*100,2))
    except (KeyError, OSError, ValueError): return 'Please upload a valid image.',400
@app.route('/classify/<filename>')
def send_file(filename): return send_from_directory(uploads,filename)
if __name__=='__main__': app.run()
