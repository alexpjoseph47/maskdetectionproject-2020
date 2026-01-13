import cv2
import numpy as np
import tensorflow as tf

# load trained model
model = tf.keras.models.load_model("mask_model.h5")

labels = ["Mask", "No Mask"]

# better cascade path usage
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

    for (x, y, w, h) in faces:
        # tighter crop around face
        y1 = y + int(0.15*h)
        y2 = y + int(0.85*h)
        x1 = x + int(0.15*w)
        x2 = x + int(0.85*w)

        face = frame[y1:y2, x1:x2]

        # skip if invalid crop
        if face.size == 0:
            continue

        # BGR -> RGB for Keras
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

        # resize same as training
        face = cv2.resize(face, (224, 224))

        # normalize same as training
        face = face / 255.0

        # add batch dimension
        face = np.expand_dims(face, axis=0)

        # softmax prediction
        pred = model.predict(face, verbose=0)
        mask_prob = pred[0][0]
        nomask_prob = pred[0][1]

        # thresholding for robustness
        if mask_prob > 0.7:
            label = "Mask"
            color = (0, 255, 0)
        else:
            label = "No Mask"
            color = (0, 0, 255)

        cv2.putText(frame, label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

    cv2.imshow("Mask Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
