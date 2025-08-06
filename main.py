import cv2
import pytesseract
from pytesseract import Output

# (uniquement pour Windows)
# pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Charger l'image
img = cv2.imread("carte-visite.jpg")

# Prétraitement
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray = cv2.GaussianBlur(gray, (3, 3), 0)
thresh = cv2.adaptiveThreshold(gray, 255,
                               cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY, 11, 2)

# OCR avec détection des mots + coordonnées
data = pytesseract.image_to_data(thresh, output_type=Output.DICT)

n_boxes = len(data['text'])
for i in range(n_boxes):
    if int(data['conf'][i]) > 30:  # filtrer les faibles confiances
        (x, y, w, h) = (data['left'][i], data['top'][i], data['width'][i], data['height'][i])
        text = data['text'][i]
        img = cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        img = cv2.putText(img, text, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

# Affichage
cv2.imshow("OCR avec boîtes", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
