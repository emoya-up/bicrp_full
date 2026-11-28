import numpy as np
import cv2
import matplotlib.pyplot as plt
import torch
import os

from rembg import remove
from facenet_pytorch import MTCNN
from PIL import Image

def cropFaces(img_path):
    '''
    args:
        img_path: path to image

    returns:
        rectangular region of image containing a face
    '''

    haar_path = 'models/haarcascade_frontalface_default.xml'

    #read img
    img = cv2.imread(img_path, cv2.IMREAD_COLOR_RGB)
    cropCoords = [] # face coordinates

    while len(cropCoords) == 0:
        #convert to grayscale
        grayImg = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) 

        # initialize the pre-trained Haar classifier
        haarClassif = cv2.CascadeClassifier(haar_path)

        # detect faces
        cropCoords = haarClassif.detectMultiScale(grayImg)
        
        for pair in cropCoords:
            if pair[2] < 0.1*img.shape[0] or pair[3] < 0.1*img.shape[1]:
                print("False positive")
                continue
            yield img[pair[1]:pair[1]+pair[3], pair[0]:pair[0]+pair[2]]

        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)


mtcnn = MTCNN(
    image_size=224,
    margin=20,
    post_process=False,       
    select_largest=True,       
    device="cuda" if torch.cuda.is_available() else "cpu",
)

def crop_face_mtcnn(path, display):
    img = cv2.imread(path, cv2.IMREAD_COLOR_RGB)

    face = mtcnn(img)  # Tensor [3, H, W] or None

    if face is None:
        print("No face detected, returning base image")
        return img

    # Convert tensor to PIL Image
    face_np = face.to(dtype=torch.uint8).detach().numpy()
    face_np = np.moveaxis(face_np, 0, -1)  # [H, W, 3]
    face_pil = Image.fromarray(face_np)

    # Remove background
    face_no_bg = remove(face_pil)

    # Paste on black background
    bg = Image.new("RGBA", face_no_bg.size, (0, 0, 0, 255))
    bg.paste(face_no_bg, mask=face_no_bg.split()[3])
    result = bg.convert("RGB")

    #result.save("output.jpg")

    if display:
        return face_np
    return np.array(result)

def crop_face_haar(img_path):
    '''
    args:
        img_path: path to image

    returns:
        rectangular region of image containing a face
    '''

    haar_path = 'models/haarcascade_frontalface_default.xml'

    #read img
    img = cv2.imread(img_path, cv2.IMREAD_COLOR_RGB)
    cropCoords = [] # face coordinates

    count = 0
    while len(cropCoords) == 0 and count <= 3:
        #convert to grayscale
        grayImg = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) 

        # initialize the pre-trained Haar classifier
        haarClassif = cv2.CascadeClassifier(haar_path)

        # detect faces
        cropCoords = haarClassif.detectMultiScale(grayImg)
        
        for pair in cropCoords:
            if pair[2] < 0.1*img.shape[0] or pair[3] < 0.1*img.shape[1]:
                continue
            return img[pair[1]:pair[1]+pair[3], pair[0]:pair[0]+pair[2]]

        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        count += 1

    print('No face detected, returning base image')
    return img

