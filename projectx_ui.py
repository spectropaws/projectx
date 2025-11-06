# -*- coding: utf-8 -*-

################################################################################
## Form generated from reading UI file 'projectx-newIqLjvq.ui'
##
## Created by: Qt User Interface Compiler version 6.10.0
##
## WARNING! All changes made in this file will be lost when recompiling UI file!
################################################################################

from PySide6.QtCore import (QCoreApplication, QDate, QDateTime, QLocale,
    QMetaObject, QObject, QPoint, QRect,
    QSize, QTime, QUrl, Qt)
from PySide6.QtGui import (QBrush, QColor, QConicalGradient, QCursor,
    QFont, QFontDatabase, QGradient, QIcon,
    QImage, QKeySequence, QLinearGradient, QPainter,
    QPalette, QPixmap, QRadialGradient, QTransform)
from PySide6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QLabel,
    QMainWindow, QPushButton, QSizePolicy, QSpacerItem,
    QStatusBar, QTabWidget, QTextEdit, QVBoxLayout,
    QWidget)

class Ui_MainWindow(object):
    def setupUi(self, MainWindow):
        if not MainWindow.objectName():
            MainWindow.setObjectName(u"MainWindow")
        MainWindow.resize(1600, 900)
        sizePolicy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        sizePolicy.setHorizontalStretch(0)
        sizePolicy.setVerticalStretch(0)
        sizePolicy.setHeightForWidth(MainWindow.sizePolicy().hasHeightForWidth())
        MainWindow.setSizePolicy(sizePolicy)
        self.centralwidget = QWidget(MainWindow)
        self.centralwidget.setObjectName(u"centralwidget")
        sizePolicy1 = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        sizePolicy1.setHorizontalStretch(1)
        sizePolicy1.setVerticalStretch(0)
        sizePolicy1.setHeightForWidth(self.centralwidget.sizePolicy().hasHeightForWidth())
        self.centralwidget.setSizePolicy(sizePolicy1)
        self.verticalLayout_4 = QVBoxLayout(self.centralwidget)
        self.verticalLayout_4.setObjectName(u"verticalLayout_4")
        self.main_frame = QFrame(self.centralwidget)
        self.main_frame.setObjectName(u"main_frame")
        sizePolicy2 = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        sizePolicy2.setHorizontalStretch(1)
        sizePolicy2.setVerticalStretch(1)
        sizePolicy2.setHeightForWidth(self.main_frame.sizePolicy().hasHeightForWidth())
        self.main_frame.setSizePolicy(sizePolicy2)
        self.main_frame.setFrameShape(QFrame.Shape.StyledPanel)
        self.main_frame.setFrameShadow(QFrame.Shadow.Raised)
        self.horizontalLayout_4 = QHBoxLayout(self.main_frame)
        self.horizontalLayout_4.setObjectName(u"horizontalLayout_4")
        self.prompt_frame = QFrame(self.main_frame)
        self.prompt_frame.setObjectName(u"prompt_frame")
        sizePolicy2.setHeightForWidth(self.prompt_frame.sizePolicy().hasHeightForWidth())
        self.prompt_frame.setSizePolicy(sizePolicy2)
        self.prompt_frame.setFrameShape(QFrame.Shape.StyledPanel)
        self.prompt_frame.setFrameShadow(QFrame.Shadow.Raised)
        self.verticalLayout = QVBoxLayout(self.prompt_frame)
        self.verticalLayout.setObjectName(u"verticalLayout")
        self.verticalLayout.setContentsMargins(-1, 12, -1, 12)
        self.label_3 = QLabel(self.prompt_frame)
        self.label_3.setObjectName(u"label_3")

        self.verticalLayout.addWidget(self.label_3)

        self.promptInput = QTextEdit(self.prompt_frame)
        self.promptInput.setObjectName(u"promptInput")

        self.verticalLayout.addWidget(self.promptInput)

        self.horizontalLayout = QHBoxLayout()
        self.horizontalLayout.setSpacing(6)
        self.horizontalLayout.setObjectName(u"horizontalLayout")
        self.horizontalLayout.setContentsMargins(-1, -1, -1, 6)
        self.generateButton = QPushButton(self.prompt_frame)
        self.generateButton.setObjectName(u"generateButton")

        self.horizontalLayout.addWidget(self.generateButton)

        self.resetButton = QPushButton(self.prompt_frame)
        self.resetButton.setObjectName(u"resetButton")

        self.horizontalLayout.addWidget(self.resetButton)


        self.verticalLayout.addLayout(self.horizontalLayout)

        self.label_4 = QLabel(self.prompt_frame)
        self.label_4.setObjectName(u"label_4")

        self.verticalLayout.addWidget(self.label_4)

        self.llmTabs = QTabWidget(self.prompt_frame)
        self.llmTabs.setObjectName(u"llmTabs")
        sizePolicy3 = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        sizePolicy3.setHorizontalStretch(0)
        sizePolicy3.setVerticalStretch(1)
        sizePolicy3.setHeightForWidth(self.llmTabs.sizePolicy().hasHeightForWidth())
        self.llmTabs.setSizePolicy(sizePolicy3)

        self.verticalLayout.addWidget(self.llmTabs)


        self.horizontalLayout_4.addWidget(self.prompt_frame)

        self.config_files_frame = QFrame(self.main_frame)
        self.config_files_frame.setObjectName(u"config_files_frame")
        sizePolicy4 = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        sizePolicy4.setHorizontalStretch(3)
        sizePolicy4.setVerticalStretch(3)
        sizePolicy4.setHeightForWidth(self.config_files_frame.sizePolicy().hasHeightForWidth())
        self.config_files_frame.setSizePolicy(sizePolicy4)
        self.config_files_frame.setFrameShape(QFrame.Shape.StyledPanel)
        self.config_files_frame.setFrameShadow(QFrame.Shadow.Raised)
        self.horizontalLayout_3 = QHBoxLayout(self.config_files_frame)
        self.horizontalLayout_3.setObjectName(u"horizontalLayout_3")
        self.old_config_frame = QFrame(self.config_files_frame)
        self.old_config_frame.setObjectName(u"old_config_frame")
        sizePolicy.setHeightForWidth(self.old_config_frame.sizePolicy().hasHeightForWidth())
        self.old_config_frame.setSizePolicy(sizePolicy)
        self.old_config_frame.setFrameShape(QFrame.Shape.StyledPanel)
        self.old_config_frame.setFrameShadow(QFrame.Shadow.Raised)
        self.verticalLayout_3 = QVBoxLayout(self.old_config_frame)
        self.verticalLayout_3.setObjectName(u"verticalLayout_3")
        self.label = QLabel(self.old_config_frame)
        self.label.setObjectName(u"label")

        self.verticalLayout_3.addWidget(self.label)

        self.oldConfigTabs = QTabWidget(self.old_config_frame)
        self.oldConfigTabs.setObjectName(u"oldConfigTabs")
        self.oldConfigTabs.setTabBarAutoHide(True)

        self.verticalLayout_3.addWidget(self.oldConfigTabs)


        self.horizontalLayout_3.addWidget(self.old_config_frame)

        self.new_config_frame = QFrame(self.config_files_frame)
        self.new_config_frame.setObjectName(u"new_config_frame")
        sizePolicy.setHeightForWidth(self.new_config_frame.sizePolicy().hasHeightForWidth())
        self.new_config_frame.setSizePolicy(sizePolicy)
        self.new_config_frame.setFrameShape(QFrame.Shape.StyledPanel)
        self.new_config_frame.setFrameShadow(QFrame.Shadow.Raised)
        self.verticalLayout_2 = QVBoxLayout(self.new_config_frame)
        self.verticalLayout_2.setObjectName(u"verticalLayout_2")
        self.label_2 = QLabel(self.new_config_frame)
        self.label_2.setObjectName(u"label_2")

        self.verticalLayout_2.addWidget(self.label_2)

        self.newConfigTabs = QTabWidget(self.new_config_frame)
        self.newConfigTabs.setObjectName(u"newConfigTabs")

        self.verticalLayout_2.addWidget(self.newConfigTabs)


        self.horizontalLayout_3.addWidget(self.new_config_frame)

        self.new_config_frame.raise_()
        self.old_config_frame.raise_()

        self.horizontalLayout_4.addWidget(self.config_files_frame)


        self.verticalLayout_4.addWidget(self.main_frame)

        self.save_buttons_frame = QFrame(self.centralwidget)
        self.save_buttons_frame.setObjectName(u"save_buttons_frame")
        sizePolicy.setHeightForWidth(self.save_buttons_frame.sizePolicy().hasHeightForWidth())
        self.save_buttons_frame.setSizePolicy(sizePolicy)
        self.save_buttons_frame.setFrameShape(QFrame.Shape.StyledPanel)
        self.save_buttons_frame.setFrameShadow(QFrame.Shadow.Raised)
        self.horizontalLayout_2 = QHBoxLayout(self.save_buttons_frame)
        self.horizontalLayout_2.setObjectName(u"horizontalLayout_2")
        self.horizontalSpacer = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.horizontalLayout_2.addItem(self.horizontalSpacer)

        self.cancel_button = QPushButton(self.save_buttons_frame)
        self.cancel_button.setObjectName(u"cancel_button")
        self.cancel_button.setEnabled(False)

        self.horizontalLayout_2.addWidget(self.cancel_button)

        self.apply_button = QPushButton(self.save_buttons_frame)
        self.apply_button.setObjectName(u"apply_button")
        self.apply_button.setEnabled(False)

        self.horizontalLayout_2.addWidget(self.apply_button)


        self.verticalLayout_4.addWidget(self.save_buttons_frame)

        MainWindow.setCentralWidget(self.centralwidget)
        self.statusbar = QStatusBar(MainWindow)
        self.statusbar.setObjectName(u"statusbar")
        MainWindow.setStatusBar(self.statusbar)

        self.retranslateUi(MainWindow)

        self.llmTabs.setCurrentIndex(-1)
        self.oldConfigTabs.setCurrentIndex(-1)
        self.newConfigTabs.setCurrentIndex(-1)


        QMetaObject.connectSlotsByName(MainWindow)
    # setupUi

    def retranslateUi(self, MainWindow):
        MainWindow.setWindowTitle(QCoreApplication.translate("MainWindow", u"MainWindow", None))
        self.label_3.setText(QCoreApplication.translate("MainWindow", u"Prompt", None))
        self.promptInput.setHtml(QCoreApplication.translate("MainWindow", u"<!DOCTYPE HTML PUBLIC \"-//W3C//DTD HTML 4.0//EN\" \"http://www.w3.org/TR/REC-html40/strict.dtd\">\n"
"<html><head><meta name=\"qrichtext\" content=\"1\" /><meta charset=\"utf-8\" /><style type=\"text/css\">\n"
"p, li { white-space: pre-wrap; }\n"
"hr { height: 1px; border-width: 0; }\n"
"li.unchecked::marker { content: \"\\2610\"; }\n"
"li.checked::marker { content: \"\\2612\"; }\n"
"</style></head><body style=\" font-family:'Rubik'; font-size:11pt; font-weight:400; font-style:normal;\">\n"
"<p style=\"-qt-paragraph-type:empty; margin-top:0px; margin-bottom:0px; margin-left:0px; margin-right:0px; -qt-block-indent:0; text-indent:0px; font-family:'Noto Sans'; font-size:10pt;\"><br /></p></body></html>", None))
        self.promptInput.setPlaceholderText(QCoreApplication.translate("MainWindow", u"Your prompt here...", None))
        self.generateButton.setText(QCoreApplication.translate("MainWindow", u"Generate", None))
        self.resetButton.setText(QCoreApplication.translate("MainWindow", u"Reset", None))
        self.label_4.setText(QCoreApplication.translate("MainWindow", u"LLM output", None))
        self.label.setText(QCoreApplication.translate("MainWindow", u"Current nix configuration", None))
        self.label_2.setText(QCoreApplication.translate("MainWindow", u"New nix configuration", None))
        self.cancel_button.setText(QCoreApplication.translate("MainWindow", u"Cancel", None))
        self.apply_button.setText(QCoreApplication.translate("MainWindow", u"Apply", None))
    # retranslateUi

