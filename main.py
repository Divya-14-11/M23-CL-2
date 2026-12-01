import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input,Conv2D,MaxPooling2D,Flatten,Dense
image = np.array([
    [1,0,1,0,1,0],
    [0,1,1,0,1,1],
    [1,0,1,0,1,0],
    [1,0,1,1,1,0],
    [0,1,1,0,1,1],
    [1,0,1,0,1,0]
])
kernel = np.array([
    [1,0,1],
    [0,1,0],
    [1,0,1]
])
print(image)
def convolve(image,kernel):
    k = kernel.shape[0]
    outsize = image.shape[0] - k + 1
    result = np.zeros((outsize,outsize))
    for i in range(outsize):
        for j in range(outsize):
            patch = image[i:i+k,j:j+k]
            result[i,j] = np.sum(patch*kernel)
    return result
featured_map = convolve(image,kernel)
print(kernel)
print(featured_map)

def maxpool(festured_map, size = 2):
        outsize = featured_map.shape[0]//2
        result = np.zeros((outsize,outsize))
        for i in range(outsize):
             for j in range(outsize):
                  window = featured_map[i * size: (i+1) * size,j * size:(j+1) * size]
                  result[i,j] = np.max(window)
        return result
pool = maxpool(featured_map,size = 2)
print(pool)

flatter = pool.flatten()
print(flatter)

model = Sequential()
model.add(Input(shape = (6,6,1)))
model.add(Conv2D(4,kernel_size = (3,3),activation = "relu"))
print(f"after conve2d {model.output_shape}")

# STEP 6

#step 8

uploaded = files.upload()
filename = list(uploaded.keys())

#step 9

def load_image(filename):
     img = load_img(filename, target_size = (32,32))
     img = img_to_array(img)
     img = img.astype('float32')/255.0
     img = np.expand_dims(img, axis=0)
     return img

def run_example():
     img = load_img(filename)
     loaded_model = load_model('classifier_keras')
     result = loaded_model.predict(img)
     predicted_index = argmax(result[0])
     rint('predicted class:', class_names[predicted_index].title())

run_example()
