import gymnasium as gym
import flappy_bird_gymnasium
import pygame

# Creating our env
env = gym.make("FlappyBird-v0", render_mode="human")
state, info = env.reset()
done = False

# Initialize PyGame keyboard
pygame.init()
screen = pygame.display.get_surface()  

# CORRECTION 1: Create a clock to limit the game speed
clock = pygame.time.Clock()

while not done:
    action = 0  # default -> 0 is no flap & 1 is flap

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            done = True
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_SPACE:
                action = 1  # flap
                
    # CORRECTION 2: Change 'done' to 'terminated' here so it doesn't overwrite your QUIT event
    state, reward, terminated, truncated, info = env.step(action)
    env.render()

    # If the bird hits a pipe or the ground, end the loop
    if terminated or truncated:
        done = True

    # Limit the game to a playable 30 frames per second
    clock.tick(30)

env.close()
pygame.quit()