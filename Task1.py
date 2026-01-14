import cv2
import numpy as np
import time

#STEP 1: APPLIES GAUSSIAN BLUR
def applyGaussian(img, x):
    return cv2.GaussianBlur(img,(x,x),0)
def generate_sobel_kernels(ksize):
    # dx=1, dy=0 gives Sobel X
    sobelX = cv2.getDerivKernels(dx=1, dy=0, ksize=ksize)
    kx, ky = sobelX
    sobelX_kernel = ky @ kx.T
    
    # dx=0, dy=1 gives Sobel Y
    sobelY = cv2.getDerivKernels(dx=0, dy=1, ksize=ksize)
    kx, ky = sobelY
    sobelY_kernel = ky @ kx.T

    return sobelX_kernel.astype(np.float32), sobelY_kernel.astype(np.float32)
#STEP 2: APPLIES HORIZONTAL AND VERTICAL SOBEL FILTER
def applySobel(img,x):
    sobelXKernel, sobelYKernel = generate_sobel_kernels(x)

    #converts image into 32 bit float
    img_f = img.astype(np.float32)

    #applies the vertical and horizontal sobel kernal to image
    sobelX = cv2.filter2D(img_f, cv2.CV_32F, sobelXKernel)
    sobelY = cv2.filter2D(img_f, cv2.CV_32F, sobelYKernel)

    #return results
    return sobelX, sobelY

#STEP 3: APPLIES NON-MAX SUPPRESSION
def applyNMS(sobelX, sobelY):
    #gets the shape of the image
    h, w = sobelX.shape

    #calculates the gradient directions of the image
    directionDegs = np.degrees(np.arctan2(sobelY, sobelX))
    directionDegs = (directionDegs + 180) % 180

    #calculates the gradient magnitudes of the image
    magnitude = np.sqrt(sobelX**2 + sobelY**2).astype(np.float32)
    magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
    #create an empty output image
    outputImage = np.zeros((h, w), dtype=np.float32)

    #for each pixel in the image
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            #gets the direction of the pixel
            angle = directionDegs[y, x]

            #quantises the direction into 4 distinct angles
            #and gets the neighbours for each
            

            #0 degrees and 180 degrees
            if (0 <= angle < 22.5) or (157.5 <= angle < 180):
                neighbours = [magnitude[y, x - 1], magnitude[y, x + 1]]
            #45 degrees
            elif 22.5 <= angle < 67.5:
                neighbours = [magnitude[y - 1, x + 1], magnitude[y + 1, x - 1]]
            #90 degrees
            elif 67.5 <= angle < 112.5:
                neighbours = [magnitude[y - 1, x], magnitude[y + 1, x]]
            #135 degrees
            elif 112.5 <= angle < 157.5:
                neighbours = [magnitude[y - 1, x - 1], magnitude[y + 1, x + 1]]

            #calculates if the current pixel is the peak of its gradient
            if neighbours and all(neighbour < magnitude[y, x] for neighbour in neighbours):
                outputImage[y, x] = magnitude[y, x]
            else:
                outputImage[y, x] = 0.0

    #normalises the output and converts to 8 bit

    return outputImage

#STEP 4: APPLIES DOUBLE THRESHOLD/HYSTERESIS THRESHOLD
def doubleThreshold(nmsImg, upperThreshold, lowerThreshold):
    
    #gets the shape of the image
    h,w = nmsImg.shape

    #breaks the pixels into 3 catagories
    
    ###above the upper threshold (strong)
    strongY,strongX = np.where(nmsImg >= upperThreshold)
    ###below the lower threshold (zero)
    zeroY, zeroX = np.where(nmsImg < lowerThreshold)
    ###inbetween the thresholds (weak)
    weakY, weakX = np.where((nmsImg <= upperThreshold) & (nmsImg >= lowerThreshold))

    #creates empty output image
    outputImg = np.zeros((h,w), dtype= np.uint8)

    #assigns each pixel in the image a value depending on its catagory (strong, weak, zero)
    outputImg[strongY, strongX] = 255
    outputImg[weakY, weakX] = 75
    outputImg[zeroY, zeroX] = 0

    #applies hysteresis threshold, ensures weak pixels not connected to sure
    #pixels are removed
    prev = np.zeros((h, w), dtype=np.float32)
    while (not (outputImg.all() == prev.all())):
        prev = outputImg
        for i in range(1, h-1):
            for j in range(1, w-1):
                if(outputImg[i][j] == 75):
                    if(connectedToSureEdge(outputImg, i, j)):
                        outputImg[i][j] = 255                       

    outputImg = np.where(outputImg == 75, 0, outputImg)
    #returns the output
    return outputImg

#checks if a pixel is connected to a sure pixel (one above the upper threshold)
def connectedToSureEdge(img, posY, posX):
    if(255 in [img[posY+1][posX-1], img[posY+1][posX],img[posY+1,posX+1],
               img[posY][posX-1],img[posY][posX+1],
               img[posY-1][posX-1],img[posY-1][posX], img[posY-1][posX+1]]):
        return True
    else:
        return False

#APPLIES CANNY FILTER
def canny(img, threshold1, threshold2):
    #applies the guassian blur to the image
    guassianImg = applyGaussian(img, 5)
    #applies the horizontal and vertical sobel filter
    sobelX, sobelY =  applySobel(guassianImg, 5)
    magnitude = np.sqrt(sobelX**2 + sobelY**2).astype(np.float32)
    #applies non-max suppression to the image
    nmsImg = applyNMS(sobelX, sobelY)
    #applies double threshold.hysteresis threshold
    dbThresholdImg = doubleThreshold(nmsImg, threshold1, threshold2)

    imgDisplay        = img.astype(np.uint8)
    guassianImgDisplay   = guassianImg.astype(np.uint8)
    sxDisplay = sobelX.astype(np.uint8)
    syDisplay = sobelY.astype(np.uint8)
    magDisplay = magnitude.astype(np.uint8)
    nmsDisplay       = nmsImg.astype(np.uint8)
    dbThresholdDisplay = dbThresholdImg.astype(np.uint8)

    #cv2.imshow("Image", imgDisplay)
    #cv2.imshow("Guassian Blur", guassianImgDisplay)
    #cv2.imshow("Sobel Magnitude", magDisplay)
    #cv2.imshow("SobelX", sxDisplay)
    #cv2.imshow("SobelY", syDisplay)
    #cv2.imshow("non-max suppression", nmsDisplay)
    #cv2.imshow("DB Threshold", dbThresholdDisplay)
    return dbThresholdImg

#DISPLAYS ALL STAGES OF THE CANNY FILTER ALONG WITH
#CV2 CANNY OUTPUT

img1 = cv2.imread('TestImage1.jpg', cv2.IMREAD_GRAYSCALE)
img2 = cv2.imread('TestImage2.jpg', cv2.IMREAD_GRAYSCALE)
img3 = cv2.imread('TestImage3.jpg', cv2.IMREAD_GRAYSCALE)
cannyOutput1 = canny(img1, 30, 12)
cannyOutput2 = canny(img2, 22, 10)
cannyOutput3 = canny(img3, 28, 12)
cv2.imshow("Canny Output: Low Complexity", cannyOutput1)
cv2.imshow("Canny Output: Medium Complexity", cannyOutput2)
cv2.imshow("Canny Output: High Complexity", cannyOutput3)
cv2.waitKey(0)
cv2.destroyAllWindows()
