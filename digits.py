import torch
from model import ConvolutionalNetwork
import numpy as np

import pygame
import cv2

loaded_model = ConvolutionalNetwork()
loaded_model.eval()
loaded_model.load_state_dict(torch.load('cnn_model_weights.pth', map_location=torch.device('cpu')))

# pygame

def draw_digit():
    pygame.init()
    window_size = 280  # 10X scale of 28x28
    display_height = window_size + 50
    screen = pygame.display.set_mode((window_size, display_height))
    pygame.display.set_caption("Draw Digit")
    clock = pygame.time.Clock()
    screen.fill((0, 0, 0))
    drawing = False
    prediction = None

    font = pygame.font.Font(None, 36)

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
            if event.type == pygame.MOUSEBUTTONDOWN:
                drawing = True
            if event.type == pygame.MOUSEBUTTONUP:
                drawing = False
                # call function for prediction
                prediction = predict_digit(screen)
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_c:
                    screen.fill((0, 0, 0))
                    prediction = None

            if event.type == pygame.MOUSEMOTION and drawing:
                pygame.draw.circle(screen, (255, 255, 255), event.pos, 16)

        # display
        if prediction is not None:
            text = font.render(f"Prediction: {prediction}", True, (0, 255, 0))
            screen.blit(text, (10, window_size + 10))

        pygame.display.flip()
        clock.tick(60)


# Process the drawing
def process_drawing(screen):
    surface = pygame.surfarray.array3d(screen)
    gray = np.dot(surface[..., :3], [0.2989, 0.587, 0.114])  # converts to grayscale
    gray = np.transpose(gray, (1, 0))  # Transpose to match MNIST orientation
    gray = cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)
    gray = gray.astype(np.float32) / 255.0
    gray = (gray - 0.5) / 0.5  # Normalize to [-1, 1]
    tensor = torch.tensor(gray, dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # [1, 1, 28, 28]
    return tensor


# Predict
def predict_digit(screen):
    image = process_drawing(screen)
    if image is None:
        return None

    loaded_model.eval()
    with torch.no_grad():
        output = loaded_model(image)
        _, prediction = torch.max(output, 1)
    return prediction.item()


draw_digit()