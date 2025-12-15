import cv2
import os
import time

def capture_images():
    # --- CONFIG ---
    dataset_dir = "dataset_raw"
    images_per_person = 30
    # --------------

    if not os.path.exists(dataset_dir):
        os.makedirs(dataset_dir)

    print("--- DATA COLLECTION PHASE ---")
    person_name = input("Enter the name of the new person: ").strip().replace(" ", "_")
    
    save_path = os.path.join(dataset_dir, person_name)
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    else:
        print(f"Warning: Folder for {person_name} already exists. Appending images.")

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("Error: Webcam not found.")
        return

    count = 0
    print(f"\nPress 's' to save a photo. Goal: {images_per_person} images.")
    print("Move your head slightly (left, right, up, down) between shots!")

    while count < images_per_person:
        ret, frame = cam.read()
        if not ret:
            break

        # Show live feed with counter
        display_frame = frame.copy()
        cv2.putText(display_frame, f"Saved: {count}/{images_per_person}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Capture - Press 's'", display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            filename = f"{person_name}_{int(time.time())}_{count}.jpg"
            cv2.imwrite(os.path.join(save_path, filename), frame)
            count += 1
            print(f"Captured {count}/{images_per_person}")
            time.sleep(0.2) # Debounce
        elif key == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()
    print(f"\nSuccess! Data saved to: {save_path}")

if __name__ == "__main__":
    capture_images()