# -*- coding: utf-8 -*-
"""Печатные шахматки 7x5 внутренних углов (8x6 клеток) для калибровки HW4.

PDF создаётся в точном масштабе: страница A4 297x210 мм, клетки square_mm.
Печатать только в масштабе 100 % («Actual size»), иначе размер клетки
изменится и его нужно измерять линейкой.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
PAGE_W, PAGE_H = 297.0, 210.0  # A4 landscape, мм
COLS, ROWS = 8, 6              # 7x5 внутренних углов


def make_board(path, square_mm, note):
    fig = plt.figure(figsize=(PAGE_W / 25.4, PAGE_H / 25.4))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, PAGE_W)
    ax.set_ylim(0.0, PAGE_H)
    ax.axis('off')

    board_w, board_h = COLS * square_mm, ROWS * square_mm
    x0, y0 = (PAGE_W - board_w) / 2.0, (PAGE_H - board_h) / 2.0
    for col in range(COLS):
        for row in range(ROWS):
            if (col + row) % 2 == 0:
                ax.add_patch(Rectangle((x0 + col * square_mm, y0 + row * square_mm),
                                       square_mm, square_mm, facecolor='black',
                                       edgecolor='none'))

    ax.text(PAGE_W / 2, PAGE_H - 5.5,
            '7×5 внутренних углов · клетка %g мм · печать 100 %%' % square_mm,
            ha='center', va='center', fontsize=7)
    ax.text(PAGE_W / 2, 3.0, note, ha='center', va='center', fontsize=6)

    # Контрольный отрезок 100 мм: если после печати он не 100 мм,
    # масштаб нарушен и клетку нужно измерить и подставить фактическую.
    bar_x, bar_y, bar_w = x0, 9.0, 100.0
    if square_mm <= 25:
        bar_y = 13.0
    ax.plot([bar_x, bar_x + bar_w], [bar_y, bar_y], color='black', lw=1.4)
    for tick in (0.0, 50.0, 100.0):
        ax.plot([bar_x + tick, bar_x + tick], [bar_y - 1.2, bar_y + 1.2],
                color='black', lw=1.0)
    ax.text(bar_x + bar_w / 2, bar_y - 4.0, 'контроль: 100 мм',
            ha='center', va='center', fontsize=6)

    path = Path(path)
    fig.savefig(path.with_suffix('.pdf'), format='pdf')
    fig.savefig(path.with_suffix('.png'), dpi=150)
    plt.close(fig)
    print('saved', path.with_suffix('.pdf'), path.with_suffix('.png'))


if __name__ == '__main__':
    make_board(HERE / 'chessboard_7x5_30mm_A4', 30.0,
               'A4, 30 мм: поля 28.5 мм по бокам и 15 мм сверху/снизу; '
               'если принтер обрезает край — возьмите версию 25 мм')
    make_board(HERE / 'chessboard_7x5_25mm_A4', 25.0,
               'A4, 25 мм: безопасные поля; в командах --square-m 0.025')
