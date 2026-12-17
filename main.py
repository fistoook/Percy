import os

# redirect error messages to a log file. tensor flows warnings trash the screen
# so let them leave in logs
#os.makedirs("logs", exist_ok=True)

#with open("logs/logs.log", "a") as log_file:
#    os.dup2(log_file.fileno(), 2)

from PySide6.QtWidgets import QApplication

from Pixie import Pixie
from Goey import Goey
from Macey import Macey
from Alan import Alan
from Goeir import Goeir
from Banky import Banky

def main():
    pixie = Pixie()

    app = QApplication()

    #goey1 = Goey()
    goey2 = Goeir()

    alan = Alan()

    banky = Banky()

    macey = Macey((goey2,), pixie, alan, banky)

    macey.logical_gates_classification()
    
    #goey2.show()
    #app.exec()

if __name__ == "__main__":
    main()