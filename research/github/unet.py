import cv2

from unet_masks import masks
from unet_covid import covid_mask
from PIL import Image


def unett(id, answer):
    if answer == 1:
        masks(id)
        covid_mask(id)
        code_img = cv2.imread(r'temp/webui/output/output_mask.png', 0)
        a1 = cv2.countNonZero(code_img)
        code_img2 = cv2.imread(r'temp/webui/output/output_mask_covid.png', 0)
        a2 = cv2.countNonZero(code_img2)

        if (a2 * 100) / a1 == 0.0:
            image = Image.open('temp/webui/output/output_mask2.png')
            image = image.convert("RGB")
            pixels = image.load()
            width, height = image.size
            for i in range(width):
                for j in range(height):
                    if pixels[i, j] == (0, 255, 0):
                        pixels[i, j] = (255, 0, 0)
            image.save('temp/webui/output/output_mask2.png')
            return 100
        else:
            if (a2 * 100) / a1 > 100:
                return 100
            else:
                return round((a2 * 100) / a1, 2)

    elif answer == 2:
        masks(id, True)
        return False
    else:
        masks(id)
        return False

# print(unett('C:\Projects\Classification of X-ray images\Pneumonia/16682.png', 1))