import pygame
import random

# Initialize pygame
pygame.init()

# Colors
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GRAY = (128, 128, 128)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)
CYAN = (0, 255, 255)
MAGENTA = (255, 0, 255)
YELLOW = (255, 255, 0)
ORANGE = (255, 165, 0)

# Game settings
BLOCK_SIZE = 30
GRID_WIDTH = 10
GRID_HEIGHT = 20
SCREEN_WIDTH = BLOCK_SIZE * (GRID_WIDTH + 6)
SCREEN_HEIGHT = BLOCK_SIZE * GRID_HEIGHT
GAME_AREA_LEFT = BLOCK_SIZE

# Tetrimino shapes
SHAPES = [
    [[1, 1, 1, 1]],  # I
    [[1, 1], [1, 1]],  # O
    [[1, 1, 1], [0, 1, 0]],  # T
    [[1, 1, 1], [1, 0, 0]],  # L
    [[1, 1, 1], [0, 0, 1]],  # J
    [[0, 1, 1], [1, 1, 0]],  # S
    [[1, 1, 0], [0, 1, 1]]   # Z
]

# Colors for each shape
COLORS = [CYAN, YELLOW, MAGENTA, ORANGE, BLUE, GREEN, RED]

class Tetrimino:
    def __init__(self):
        self.shape_idx = random.randint(0, len(SHAPES) - 1)
        self.shape = SHAPES[self.shape_idx]
        self.color = COLORS[self.shape_idx]
        self.x = GRID_WIDTH // 2 - len(self.shape[0]) // 2
        self.y = 0

    def rotate(self):
        # Transpose the shape matrix and reverse each row to rotate 90 degrees
        rows = len(self.shape)
        cols = len(self.shape[0])
        rotated = [[0 for _ in range(rows)] for _ in range(cols)]
        for r in range(rows):
            for c in range(cols):
                rotated[c][rows - 1 - r] = self.shape[r][c]
        return rotated

class TetrisGame:
    def __init__(self):
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("Tetris")
        self.clock = pygame.time.Clock()
        self.grid = [[0 for _ in range(GRID_WIDTH)] for _ in range(GRID_HEIGHT)]
        self.current_piece = Tetrimino()
        self.next_piece = Tetrimino()
        self.game_over = False
        self.score = 0
        self.level = 1
        self.lines_cleared = 0
        self.fall_speed = 0.5  # seconds
        self.fall_time = 0

    def draw_grid(self):
        for y in range(GRID_HEIGHT):
            for x in range(GRID_WIDTH):
                pygame.draw.rect(
                    self.screen,
                    GRAY if self.grid[y][x] == 0 else COLORS[self.grid[y][x] - 1],
                    (GAME_AREA_LEFT + x * BLOCK_SIZE, y * BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE),
                    0 if self.grid[y][x] else 1
                )

    def draw_current_piece(self):
        for y in range(len(self.current_piece.shape)):
            for x in range(len(self.current_piece.shape[0])):
                if self.current_piece.shape[y][x]:
                    pygame.draw.rect(
                        self.screen,
                        self.current_piece.color,
                        (
                            GAME_AREA_LEFT + (self.current_piece.x + x) * BLOCK_SIZE,
                            (self.current_piece.y + y) * BLOCK_SIZE,
                            BLOCK_SIZE, BLOCK_SIZE
                        )
                    )

    def draw_next_piece(self):
        next_x = GAME_AREA_LEFT + GRID_WIDTH * BLOCK_SIZE + 20
        next_y = 50
        font = pygame.font.SysFont(None, 30)
        label = font.render("Next:", 1, WHITE)
        self.screen.blit(label, (next_x, next_y - 30))

        for y in range(len(self.next_piece.shape)):
            for x in range(len(self.next_piece.shape[0])):
                if self.next_piece.shape[y][x]:
                    pygame.draw.rect(
                        self.screen,
                        self.next_piece.color,
                        (
                            next_x + x * BLOCK_SIZE,
                            next_y + y * BLOCK_SIZE,
                            BLOCK_SIZE, BLOCK_SIZE
                        )
                    )

    def draw_score(self):
        font = pygame.font.SysFont(None, 30)
        score_text = font.render(f"Score: {self.score}", 1, WHITE)
        level_text = font.render(f"Level: {self.level}", 1, WHITE)
        lines_text = font.render(f"Lines: {self.lines_cleared}", 1, WHITE)
        self.screen.blit(score_text, (GAME_AREA_LEFT + GRID_WIDTH * BLOCK_SIZE + 20, 150))
        self.screen.blit(level_text, (GAME_AREA_LEFT + GRID_WIDTH * BLOCK_SIZE + 20, 180))
        self.screen.blit(lines_text, (GAME_AREA_LEFT + GRID_WIDTH * BLOCK_SIZE + 20, 210))

    def valid_position(self, shape=None, x=None, y=None):
        if shape is None:
            shape = self.current_piece.shape
        if x is None:
            x = self.current_piece.x
        if y is None:
            y = self.current_piece.y

        for r in range(len(shape)):
            for c in range(len(shape[0])):
                if shape[r][c]:
                    if (x + c < 0 or x + c >= GRID_WIDTH or
                        y + r >= GRID_HEIGHT or
                        (y + r >= 0 and self.grid[y + r][x + c])):
                        return False
        return True

    def merge_piece(self):
        for r in range(len(self.current_piece.shape)):
            for c in range(len(self.current_piece.shape[0])):
                if self.current_piece.shape[r][c]:
                    if self.current_piece.y + r >= 0:
                        self.grid[self.current_piece.y + r][self.current_piece.x + c] = self.current_piece.shape_idx + 1

    def clear_lines(self):
        lines_to_clear = []
        for r in range(GRID_HEIGHT):
            if all(self.grid[r]):
                lines_to_clear.append(r)

        for line in lines_to_clear:
            del self.grid[line]
            self.grid.insert(0, [0 for _ in range(GRID_WIDTH)])

        if lines_to_clear:
            self.lines_cleared += len(lines_to_clear)
            self.score += (len(lines_to_clear) ** 2) * 100 * self.level
            self.level = self.lines_cleared // 10 + 1
            self.fall_speed = max(0.05, 0.5 - (self.level - 1) * 0.05)

    def new_piece(self):
        self.current_piece = self.next_piece
        self.next_piece = Tetrimino()
        if not self.valid_position():
            self.game_over = True

    def reset(self):
        self.grid = [[0 for _ in range(GRID_WIDTH)] for _ in range(GRID_HEIGHT)]
        self.current_piece = Tetrimino()
        self.next_piece = Tetrimino()
        self.game_over = False
        self.score = 0
        self.level = 1
        self.lines_cleared = 0
        self.fall_speed = 0.5

    def run(self):
        while not self.game_over:
            self.fall_time += self.clock.get_rawtime()
            self.clock.tick()

            if self.fall_time / 1000 > self.fall_speed:
                self.fall_time = 0
                if self.valid_position(y=self.current_piece.y + 1):
                    self.current_piece.y += 1
                else:
                    self.merge_piece()
                    self.clear_lines()
                    self.new_piece()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.game_over = True
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_LEFT:
                        if self.valid_position(x=self.current_piece.x - 1):
                            self.current_piece.x -= 1
                    elif event.key == pygame.K_RIGHT:
                        if self.valid_position(x=self.current_piece.x + 1):
                            self.current_piece.x += 1
                    elif event.key == pygame.K_DOWN:
                        if self.valid_position(y=self.current_piece.y + 1):
                            self.current_piece.y += 1
                    elif event.key == pygame.K_UP:
                        rotated = self.current_piece.rotate()
                        if self.valid_position(shape=rotated):
                            self.current_piece.shape = rotated
                    elif event.key == pygame.K_SPACE:
                        while self.valid_position(y=self.current_piece.y + 1):
                            self.current_piece.y += 1
                        self.merge_piece()
                        self.clear_lines()
                        self.new_piece()

            self.screen.fill(BLACK)
            self.draw_grid()
            self.draw_current_piece()
            self.draw_next_piece()
            self.draw_score()
            pygame.display.flip()

        font = pygame.font.SysFont(None, 48)
        game_over_text = font.render("GAME OVER", 1, RED)
        score_text = font.render(f"Final Score: {self.score}", 1, WHITE)
        restart_text = font.render("Press R to Restart", 1, WHITE)
        self.screen.blit(game_over_text, (SCREEN_WIDTH // 2 - 100, SCREEN_HEIGHT // 2 - 50))
        self.screen.blit(score_text, (SCREEN_WIDTH // 2 - 120, SCREEN_HEIGHT // 2))
        self.screen.blit(restart_text, (SCREEN_WIDTH // 2 - 100, SCREEN_HEIGHT // 2 + 50))
        pygame.display.flip()

        waiting = True
        while waiting:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    waiting = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_r:
                        self.reset()
                        waiting = False
                    elif event.key == pygame.K_q:
                        waiting = False

        pygame.quit()

if __name__ == "__main__":
    game = TetrisGame()
    game.run()
