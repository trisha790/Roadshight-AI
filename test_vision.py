
import cv2
from vision_utils import process_road_image

# Replace this with the path to one of your pothole images
image_path = "test/images/41_jpg.rf.8f95f446c589335f9ae1b642af1c4e85.jpg"

results = process_road_image(image_path)

# Display processing stages
for name, image in results.items():

    cv2.imshow(name, image)

cv2.waitKey(0)
cv2.destroyAllWindows()
