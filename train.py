from tensorflow.keras.preprocessing.image import ImageDataGenerator
from model import create_model

IMG_SIZE = 128
BATCH_SIZE = 8
EPOCHS = 8

train_gen = ImageDataGenerator(rescale=1./255)
test_gen = ImageDataGenerator(rescale=1./255)

train_data = train_gen.flow_from_directory(
    'dataset/train',
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

test_data = test_gen.flow_from_directory(
    'dataset/test',
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

model = create_model()

model.fit(
    train_data,
    validation_data=test_data,
    epochs=EPOCHS
)

model.save("sugarcane_model.h5")
print("✅ Model trained successfully")
