import cv2 as cv
import numpy as np

img = cv.imread('photos/dog&cat.jpg')
cv.imshow('Dog & Cat', img)

blank = np.zeros(img.shape, dtype='uint8')
cv.imshow('Blank Image', blank)

# converting to grayscale
grey = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
cv.imshow('Greyed Dog & Cat', grey)

blur = cv.GaussianBlur(grey, (7,7), cv.BORDER_DEFAULT)
cv.imshow('Blurred Greyed Dog & Cat', blur)

canny = cv.Canny(blur, 125, 175)
cv.imshow('Canny Edges', canny)

""" ret, tresh = cv.threshold(grey, 125, 255, cv.THRESH_BINARY)
cv.imshow('Thresholded Dog & Cat', tresh) """

contours, hierarchies = cv.findContours(canny, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)
print(f'{len(contours)} contours found!')

cv.drawContours(blank, contours, -1, (0,255,0), 1)
cv.imshow('Contours Drawn', blank)

cv.waitKey(0)