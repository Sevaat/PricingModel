import subprocess

from scripts.init_database import init_database
from scripts.reset_database import reset_database
from scripts.run_training import run_training


def main():
    print("=" * 60)
    answer = ''
    while True:
        print('Имеется ли у вас БД?')
        print('Да / Нет')
        answer = input()
        if answer in ['Да', 'Нет']:
            break
        print('Ответ не опознан, повторите попытку...')


    if answer == 'Да':
        print("=" * 60)
        answer = ''
        while True:
            print('Хотите ли очистить ранее созданную базу данных с таблицами?')
            print('Да / Нет')
            answer = input()
            if answer in ['Да', 'Нет']:
                break
            print('Ответ не опознан, повторите попытку...')
        if answer == 'Да':
            reset_database()
    else:
        init_database()

    print("=" * 60)
    answer = ''
    while True:
        print('Хотите ли загрузить данные из CSV и обучить модель?')
        print('Да / Нет')
        answer = input()
        if answer in ['Да', 'Нет']:
            break
        print('Ответ не опознан, повторите попытку...')


    if answer == 'Да':
        print("=" * 60)
        answer = ''
        while True:
            print('Какую модель выбрать?')
            print('random_forest, gradient_boosting, xgboost, lightgbm')
            answer = input()
            if answer in ['random_forest', 'gradient_boosting', 'xgboost', 'lightgbm']:
                break
            print('Ответ не опознан, повторите попытку...')
        subprocess.run([
            "python",
            "scripts/run_training.py",
            "--csv", "data/raw/csv_data.csv",
            "--model", answer
        ])

    print("=" * 60)
    answer = ''
    while True:
        print('Хотите сделать базовый прогноз на 7 дней?')
        print('Да / Нет')
        answer = input()
        if answer in ['Да', 'Нет']:
            break
        print('Ответ не опознан, повторите попытку...')

    if answer == 'Да':
        subprocess.run([
            "python",
            "scripts/run_prediction.py",
            "--days", 7,
        ])

    print("=" * 60)
    answer = ''
    while True:
        print('Хотите сделать прогноз с доверительным интервалом?')
        print('Да / Нет')
        answer = input()
        if answer in ['Да', 'Нет']:
            break
        print('Ответ не опознан, повторите попытку...')

    if answer == 'Да':
        subprocess.run([
            "python",
            "scripts/run_prediction.py",
            "--confidence",
            "--output", "predictions.csv",
        ])

    print("=" * 60)
    answer = ''
    while True:
        print('Хотите отфильтровать по компании?')
        print('Да / Нет')
        answer = input()
        if answer in ['Да', 'Нет']:
            break
        print('Ответ не опознан, повторите попытку...')

    if answer == 'Да':
        print("=" * 60)
        answer = ''
        print('Введите название компании?')
        answer = input()
        subprocess.run([
            "python",
            "scripts/run_prediction.py",
            "--company", answer
        ])

    print("=" * 60)
    answer = ''
    while True:
        print('Хотите отфильтровать по продукту?')
        print('Да / Нет')
        answer = input()
        if answer in ['Да', 'Нет']:
            break
        print('Ответ не опознан, повторите попытку...')

    if answer == 'Да':
        print("=" * 60)
        answer = ''
        print('Введите название продукта?')
        answer = input()
        subprocess.run([
            "python",
            "scripts/run_prediction.py",
            "--product", answer
        ])

    print('Работа программы завершена! Спасибо!')
