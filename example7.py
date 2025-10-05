import cv2   #opencv
import time  #delay
import imutils  #resize

cam = cv2.VideoCapture(0)  #cam id
time.sleep(0)
firstFrame=None#nothing is there to run in while loop further
area = 500#minimum value we r giving for contours

while True:
    _,img = cam.read()   #read from the camera
    text = "Normal"
    img = imutils.resize(img, width=1000)  #resize
    grayImg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)   #color 2 gray scale img
    gaussianImg = cv2.GaussianBlur(grayImg, (21, 21), 0)  #Smoothened
    
    if firstFrame is None:
            firstFrame = gaussianImg  #now gaussianimg is stored in first frame,now it is not none
            continue
    imgDiff = cv2.absdiff(firstFrame, gaussianImg)  #absolute difference, comparing current img and first frame(first gaussianimg)
    threshImg = cv2.threshold(imgDiff, 25, 255, cv2.THRESH_BINARY)[1]#black,white,grey value
    threshImg = cv2.dilate(threshImg, None, iterations=2) #left overs- erotion or dilation(removing ever leftovers)
    cnts = cv2.findContours(threshImg.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)#make Complete contours(finding those rectangles)
    cnts = imutils.grab_contours(cnts)#cropping those contours and stored in cnts
    
    for c in cnts:
            if cv2.contourArea(c) < area:   #make full area
                    continue#if less than 500 skips it
            (x, y, w, h) = cv2.boundingRect(c)#edges of boundaries of rectangle
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)#assigning those edges
            text = "Moving Object detected"#syntex for writing it on the video

    print(text)
    cv2.putText(img, text, (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    cv2.imshow("cameraFeed",img)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break


cam.release()
cv2.destroyAllWindows()
