import glob
import os                         
import numpy as np
import matplotlib
import matplotlib.pyplot as plt 
import time
import cv2
import warnings
warnings.filterwarnings('ignore')
import bilateral as b
if __name__ is '__main__':
    c=0
    data=[]
    label=[]    
    path="Dataset_frame/"
    files_and_directories = os.listdir(path)
    for i in files_and_directories:
        file=path+"//"+i              
        path1=os.listdir(file)    
        for j in path1:
                imagepath=file+"//"+j       
                if ".jpg" in imagepath :
                    if "grasper" in imagepath:                       
                        label.append(0)
                    elif "bipolar" in imagepath:
                        label.append(1)
                    elif "hook" in imagepath:
                        label.append(2)
                    elif "scis" in imagepath:
                        label.append(3)
                    elif "clipper" in imagepath:
                        label.append(4)
                    elif "irrigator" in imagepath:
                        label.append(5)
                    elif "specimen" in imagepath:
                        label.append(6)
                    I = cv2.imread(imagepath)
                    image=cv2.resize(I,(224,224))
                    preprocess=b.Rapid_bilateralFilter(image, 3, 30, 80)
                    import VGG #spatio feature
                    vgg_output=VGG.VGG_(preprocess)
                    import LSTM#temporal feature
                    lstm_output=LSTM.LSTM_()
                    data.append('vgg_output');data.append('lstm_output');
                    
    import Classifier
    label= np.load("Traindata\\Train_label3.npy")
    data= np.load("Traindata\\Train_data3.npy")       
    train_model=Classifier.Softmax_LSTM(data,label,"model2")
   