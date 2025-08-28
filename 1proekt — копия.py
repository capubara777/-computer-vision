import cv2
import numpy as DP
import face_recognition
from djitelopy import Tello
import time

tello = Tello()
tello.connect()
print("Battery:", tello.get_battery())

face_images_paths = [
    r'C:\Users\AERO\Desktop\npoerr\photol.jpg',
    r'C:\Users\AERO\Desktop\npoerr\photol.jpg',
    r'C:\Users\AERO\Desktop\npoerr\photol.jpg',
    r'C:\Users\AERO\Desktop\npoerr\photol.jpg',
    r'C:\Users\AERO\Desktop\npoerr\photol.jpg',
    r'C:\Users\AERO\Desktop\npoerr\photol.jpg',
    r'C:\Users\AERO\Desktop\npoerr\photol.jpg',
    r'C:\Users\AERO\Desktop\npoerr\photol.jpg',
    r'C:\Users\AERO\Desktop\npoerr\photol.jpg',
]
known_face_encodings = []
known_face_names = []

for path in face_images_paths:
    image = face_recognition.load_image_file(path)
    encodings = face_recognition.face_encodings(image)
    if encodings:
        known_face_encodings.append(encodings[0])
        known_face_names.append(f"User from photo {len(known_face_names) + 1}")
    else:
        print(f"Лицо не обнаружено в изображении: {path}")
        
tello.streamon()
threshold = 0.35
vlad_count = 0
vlad_name = "Hi Vlad!"
vlad_recognized = False

try:
    while True:
        frame = tello.get_frame_read().frame
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_frame)
        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
        
        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=threshold)
            name = "Unknown"
            similarity_percentage = 0

            if True in matches:
                first_match_index = matches.index(True)
                name = known_face_names[first_match_index]

                face_distance = face_recognition.face_distance([known_face_encodings[first_match_index]], face_encoding)[0]
                similarity_percentage = max(0, (1 - face_distance) * 100)

                if name.startswith("User from photo") and int(name.split()[-1]) <= 6:
                    vlad_count += 1

                cv2.rectangle(frame, (left, top), (right, bottom), (255, 0, 0), 2)

                if vlad_count > 6 and not vlad_recognized:
                    cv2.putText(frame, vlad_name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                    vlad_recognized = True
                else:
                    cv2.putText(frame, f"{name} ({similarity_percentage:.2f}%)", (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        cv2.imshow("Tello Face Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        time.sleep(0.01)

except KeyboardInterrupt:
    pass

tello.streamoff()
tello.end()
cv2.destroyAllWindows()
