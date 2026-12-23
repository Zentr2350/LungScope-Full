from PIL import Image

NUMBER_MASKS = 112

loshari = []
for number in range(NUMBER_MASKS):
    im = Image.open(f'train_lung_masks/img_{number}.png')
    pixels = im.load()
    im1 = Image.open(f'train_images/img_{number}.png')
    pixels2 = im1.load()
    x, y = im.size
    n = 0
    sr = [0, 0]

    for i in range(x):
        for j in range(y):
            if pixels[i, j] == 255:
                sr[0] += i
                sr[1] += j
                n += 1
    sr[0] /= n
    sr[1] /= n
    xx, yy = round(sr[0] - 128), round(sr[1] - 128)
    pixels1 = []

    for i in range(x):
        qq = []
        for j in range(y):
            qq.append(pixels[i, j])
        pixels1.append(qq)

    for i in range(x):
        for j in range(y):
            if pixels[i, j] != 0:
                pixels[i, j] = 0

    for i in range(x):
        for j in range(y):
            if pixels1[i][j] != 0:
                if i - xx < 0 or j - yy < 0:
                    loshari.append(number)
                try:
                    pixels1[i][j] = pixels2[i, j]
                except:
                    if number not in loshari:
                        loshari.append(number)
    if number not in loshari:
        for i in range(x):
            for j in range(y):
                if pixels1[i][j] != 0:
                    if i - xx < 0 or j - yy < 0:
                        loshari.append(number)
                    try:
                        pixels[i - xx, j - yy] = pixels1[i][j]
                    except:
                        if number not in loshari:
                            loshari.append(number)


    im.save(f"train_lung_masks/img_{number}.png")

for num in loshari:
    im = Image.open(f"train_lung_masks1/img_{num}.png")
    pixels = im.load()
    im1 = Image.open(f'train_images/img_{num}.png')
    x, y = im.size
    n = 0
    sr = [0, 0]
    resized_image = im.resize((x // 2, y // 2))
    x, y = im.size
    pixels1 = resized_image.load()
    resized_image = im1.resize((x // 2, y // 2))
    pixels2 = resized_image.load()
    x1, y1 = resized_image.size
    for i in range(x):
        for j in range(y):
            pixels[i, j] = 0

    for i in range(x1):
        for j in range(y1):
            if pixels1[i, j] != 0:
                sr[0] += i
                sr[1] += j
                n += 1
    for i in range(x1):
        for j in range(y1):
            if pixels1[i, j] != 0:
                pixels1[i, j] = pixels2[i, j]
    sr[0] /= n
    sr[1] /= n
    xx, yy = round(sr[0] - 128), round(sr[1] - 128)
    for i in range(x1):
        for j in range(y1):
            if pixels1[i, j] != 0:
                pixels[i - xx, j - yy] = pixels1[i, j]
    im.save(f"train_lung_masks/img_{num}.png")

# for number in range(NUMBER_MASKS):
#     im = Image.open(f'train_lung_masks/img_{number}.png')
#     pixels = im.load()  # список с пикселями
#     x, y = im.size  # ширина (x) и высота (y) изображения
#     genii = []
#
#     f = True
#     for i in range(x):
#         if f:
#             for j in range(y):
#                 if (pixels[i, j]) != 0:
#                     genii.append(i)
#                     f = False
#                     break
#         else:
#             break
#
#     f = True
#     for i in range(y):
#         if f:
#             for j in range(x):
#                 if (pixels[j, i]) != 0:
#                     genii.append(i)
#                     f = False
#                     break
#         else:
#             break
#
#     f = True
#     for i in range(x - 1, 0, -1):
#         if f:
#             for j in range(y):
#                 if (pixels[i, j]) != 0:
#                     genii.append(i)
#                     f = False
#                     break
#         else:
#             f = False
#
#     f = True
#     for i in range(y - 1, 0, -1):
#         if f:
#             for j in range(x):
#                 if (pixels[j, i]) != 0:
#                     genii.append(i)
#                     f = False
#                     break
#         else:
#             f = False
#
#     ni = im.crop((0 + genii[0], 0 + genii[1], genii[2], genii[3]))
#     # 256 - genii[2], 256 - genii[3]
#
#     if abs(genii[1] - genii[3]) < abs(genii[0] - genii[2]):
#         new_width = 256
#         new_height = round(new_width * abs(genii[1] - genii[3]) / abs(genii[0] - genii[2]))
#     else:
#         new_height = 256
#         new_width = round(new_height * abs(genii[0] - genii[2]) / abs(genii[1] - genii[3]))
#
#     img = ni.resize((round(new_width), round(new_height)), Image.LANCZOS)
#
#     imngr = Image.new("L", (256, 256), (0))
#
#     pixels2 = imngr.load()  # список с пикселями
#     x1, y1 = imngr.size
#
#     pixels3 = img.load()  # список с пикселями
#     for i in range((x1 - new_width) // 2, (x1 - new_width) // 2 + new_width):
#         for j in range((y1 - new_height) // 2, (y1 - new_height) // 2 + new_height):
#             # print(i, j, i - (x1 - new_width) // 2, j - (y1 - new_height) // 2)
#             pixels2[i, j] = pixels3[i - (x1 - new_width) // 2, j - (y1 - new_height) // 2]
#
#     # img.show()
#     imngr.save(f'train_lung_masks/img_{number}.png')
