import argparse, json
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers

p=argparse.ArgumentParser()
p.add_argument('--model', choices=['cnn','resnet','vgg'], default='cnn')
p.add_argument('--epochs', type=int, default=5)
a=p.parse_args()
root=Path(__file__).resolve().parent
train=tf.keras.utils.image_dataset_from_directory(root/'train', image_size=(150,150), batch_size=16, seed=42)
names=train.class_names
assert len(names)==15, f'Expected 15 classes, found {len(names)}'
test=tf.keras.utils.image_dataset_from_directory(root/'test', class_names=names, image_size=(150,150), batch_size=16, shuffle=False)
if a.model=='cnn':
    model=tf.keras.Sequential([layers.Input((150,150,3)),layers.Rescaling(1./255),layers.Conv2D(32,3,activation='relu'),layers.MaxPooling2D(),layers.Conv2D(32,3,activation='relu'),layers.MaxPooling2D(),layers.Flatten(),layers.Dense(128,activation='relu'),layers.Dense(len(names),activation='softmax')])
else:
    inputs=layers.Input((150,150,3))
    if a.model=='resnet':
        base=tf.keras.applications.ResNet152V2(include_top=False,weights='imagenet',input_shape=(150,150,3))
        x=layers.Rescaling(1./127.5,offset=-1)(inputs)
    else:
        base=tf.keras.applications.VGG16(include_top=False,weights='imagenet',input_shape=(150,150,3))
        x=tf.keras.applications.vgg16.preprocess_input(inputs)
    base.trainable=False
    x=base(x,training=False)
    x=layers.GlobalAveragePooling2D()(x)
    outputs=layers.Dense(len(names),activation='softmax')(x)
    model=tf.keras.Model(inputs,outputs)
model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])
model.fit(train.prefetch(tf.data.AUTOTUNE),epochs=a.epochs)
loss,acc=model.evaluate(test)
print(f'Test accuracy: {acc:.2%}')
model.save(root/f'{a.model}.keras')
(root/f'{a.model}_labels.json').write_text(json.dumps(names))
