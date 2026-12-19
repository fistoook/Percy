import os

# redirect error messages to a log file. tensor flows warnings trash the screen
# so let them leave in logs
#os.makedirs("logs", exist_ok=True)

#with open("logs/logs.log", "a") as log_file:
#    os.dup2(log_file.fileno(), 2)

from PySide6.QtWidgets import QApplication

from data.Pixie import Pixie
from visualization.Goey import Goey
from Macey import Macey
from visualization.Alan import Alan
from visualization.Goeir import Goeir
from data.Banky import Banky

def main():
    pixie = Pixie()

    app = QApplication()

    #goey1 = Goey()
    goey2 = Goeir()

    alan = Alan()

    banky = Banky()

    macey = Macey((goey2,), pixie, alan, banky)

    macey.gate_classification()
    
    #goey2.show()
    #app.exec()

if __name__ == "__main__":
    main()