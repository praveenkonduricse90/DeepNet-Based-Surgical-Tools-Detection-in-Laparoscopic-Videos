
import warnings
warnings.filterwarnings('ignore')
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import bilateral as b

if __name__ is '__main__':

    model_path = 'model2'
    model = load_model(model_path)
    frame_count=0
    cam = cv2.VideoCapture("Dataset/video01.mp4")
    totalframecount= int(cam.get(cv2.CAP_PROP_FRAME_COUNT))
    print("The total number of frames in this video is ", totalframecount)
    grasper_frame=[];bipolar_frame=[];label=[];hook_frame=[];scissors_frame=[];clipper_frame=[];
    irrigator_frame=[];specimen_frame=[]
    while(True):     
        # reading from frame
        ret,prev_frame = cam.read()
        if ret:
            ret, curr_frame = cam.read()
    ######### Noise removal with guided filter ################
            image=cv2.resize(curr_frame,(224,224))
            preprocess=b.Rapid_bilateralFilter(image, 3, 30, 80)
            import VGG
            vgg_output=VGG.VGG_(preprocess)
            import LSTM
            test_data=LSTM.LSTM_(preprocess)
            test_data = image.reshape(-1, 224,224, 3)                                                                          
            test_data = test_data.astype('float32')
            test_data = test_data / 255.
            prediction=model.predict(test_data) 
            max_index=np.argmax(prediction)
            frame_count+=1
            if max_index==0:
                curr_frame = cv2.putText(curr_frame,'--grasper--', (10,25), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 1, cv2.LINE_AA)
                grasper_frame.append(frame_count)
                print(frame_count)
                label.append("grasper")
                    
            elif max_index==1:
                curr_frame = cv2.putText(curr_frame,'--bipolar--', (10,25), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 1, cv2.LINE_AA)
                bipolar_frame.append(frame_count)
                label.append("bipolar")
                print("bipolar : ",frame_count)
                
            elif max_index==2:
                curr_frame = cv2.putText(curr_frame,'--hook--', (10,25), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 1, cv2.LINE_AA)
                hook_frame.append(frame_count)
                label.append("hook")
                print("hook : ",frame_count)
    
            elif max_index==3:
                curr_frame = cv2.putText(curr_frame,'--scissors--', (10,25), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 1, cv2.LINE_AA)
                scissors_frame.append(frame_count)
                label.append("scissors")
                print("scissors : ",frame_count)
                
            elif max_index==4:
                curr_frame = cv2.putText(curr_frame,'--clipper--', (10,25), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 1, cv2.LINE_AA)
                clipper_frame.append(frame_count)
                label.append("clipper")
                print("clipper : ",frame_count)
                
            elif max_index==5:
                curr_frame = cv2.putText(curr_frame,'--irrigator--', (10,25), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 1, cv2.LINE_AA)
                irrigator_frame.append(frame_count)
                label.append("irrigator")
                print("irrigator : ",frame_count)
                
            elif max_index==6:
                curr_frame = cv2.putText(curr_frame,'--specimen--', (10,25), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 1, cv2.LINE_AA)
                specimen_frame.append(frame_count)
                label.append("specimen")
                print("specimen : ",frame_count)
            cv2.imshow('frame',curr_frame)         
    
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break    
    cam.release()
    cv2.waitKey(0)
    cv2.destroyAllWindows()        
            



















