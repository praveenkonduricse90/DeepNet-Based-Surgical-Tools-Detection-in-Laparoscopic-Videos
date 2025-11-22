import numpy as np
import cv2
import math

def Rapid_bilateralFilter(img, radius, sigmaColor, sigmaSpace):
    ########non linear image #######
    MedianPic = cv2.medianBlur(img, 5)
    
    ##########Edge preserve process###########
    blur = cv2.bilateralFilter(MedianPic,9,75,75)
    
    #############noise removal######
    image=cv2.cvtColor(blur,cv2.COLOR_BGR2GRAY)
    se=cv2.getStructuringElement(cv2.MORPH_RECT , (8,8))
    bg=cv2.morphologyEx(image, cv2.MORPH_DILATE, se)
    out_gray=cv2.divide(image, bg, scale=255)
    out_binary=cv2.threshold(out_gray, 0, 255, cv2.THRESH_OTSU )[1] 
    
    
    B, G, R = cv2.split(img)

    B_tran, G_tran, R_tran = cv2.split(img)

    img_height = len(B)

    img_width = len(B[0])
    #print("yes")

    # Calculate the gray value template coefficient table

    color_coeff = -0.5/(sigmaColor * sigmaColor)

    weight_color = [] # Store the square of the color difference

    for i in range(256):

        weight_color.append(np.exp(i * i * color_coeff))

    # Calculating space template

    space_coeff = -0.5/(sigmaSpace * sigmaSpace)

    weight_space = [] # Store template coefficient

    weight_space_row = [] # Store the x-axis position of the template

    weight_space_col = [] # Store the y-axis position of the template

    maxk = 0

    for i in range(-radius, radius+1):

        for j in range(-radius, radius+1):

            r_square = i*i + j*j

            r = np.sqrt(r_square)

            weight_space.append(np.exp(r_square * space_coeff))

            weight_space_row.append(i)

            weight_space_col.append(j)

            maxk = maxk + 1

    # Perform filtering

    for row in range(img_height):

        for col in range(img_width):

            value = 0

            weight = 0

            for i in range(maxk):

                m = row + weight_space_row[i]

                n = col + weight_space_col[i]

                if m <0 or n <0 or m >= img_height or n >= img_width:

                    val = 0

                else:

                    val = B[m][n]

                w = np.float32(weight_space[i]) * np.float32(weight_color[np.abs(val-B[row][col])])

                value = value + val * w

                weight = weight + w

            B_tran[row][col] = np.uint8(value/weight)


    for row in range(img_height):

        for col in range(img_width):

            value = 0

            weight = 0

            for i in range(maxk):

                m = row + weight_space_row[i]

                n = col + weight_space_col[i]

                if m <0 or n <0 or m >= img_height or n >= img_width:

                    val = 0

                else:

                    val = G[m][n]

                w = np.float32(weight_space[i]) * np.float32(weight_color[np.abs(val-G[row][col])])

                value = value + val * w

                weight = weight + w

            G_tran[row][col] = np.uint8(value/weight)


    for row in range(img_height):

        for col in range(img_width):

            value = 0

            weight = 0

            for i in range(maxk):

                m = row + weight_space_row[i]

                n = col + weight_space_col[i]

                if m <0 or n <0 or m >= img_height or n >= img_width:

                    val = 0

                else:

                    val = R[m][n]

                w = np.float32(weight_space[i]) * np.float32(weight_color[np.abs(val-R[row][col])])

                value = value + val * w

                weight = weight + w

            R_tran[row][col] = np.uint8(value/weight)

    return out_binary