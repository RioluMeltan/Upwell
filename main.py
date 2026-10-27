import pathlib, tomllib
from nicegui import ui

default_config = '''[QOL]
view_mode = "dark"'''

if pathlib.Path('config.toml'): 
    with open('config.toml', 'w') as conf: 
        conf.write(default_config)
else: 
    with open('config.toml', 'rb') as conf: 
        config = tomllib.load(conf)
conf.close()

@ui.page('/main')
def main(): 
    ui.label('test')

ui.run(main)