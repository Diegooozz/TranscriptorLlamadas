# 🐾 Tole Tole · Transcriptor de Llamadas

Transcribe en vivo tu micrófono ("Yo") y el audio de la PC ("Ellos") con Whisper, todo en local.
Guarda la conversación en `Documentos/Transcripciones`.

## Funciones
- **Transcripción en vivo** en más de 20 idiomas (español, inglés, francés, alemán, japonés...), con detección automática.
  Mientras alguien habla, el texto aparece en la franja "en vivo" y se actualiza cada segundo. Al terminar la frase
  se transcribe completa y queda en la lista y en el archivo. Las frases largas se cortan en una pausa natural
  (máximo 25 s), no a mitad de palabra.
- **Traducción sin internet** a otro idioma, con modelos de Argos Translate. Cada par se descarga la primera vez y,
  si no hay modelo directo, traduce pasando por inglés.
- **Asistente IA local** (Ollama + `qwen2.5:3b`): pregunta sobre la llamada, pide un resumen o los pendientes.
  Es gratis, no usa internet ni gasta tokens. Ollama se abre solo cuando haces una pregunta y se cierra al salir.
- **Sugerencia de respuestas**: cuando "Ellos" hace una pregunta, aparece en el panel derecho la pregunta y tres posibles
  respuestas (una afirmativa, una negativa y una que pide tiempo o detalles). Si la pregunta es en inglés (u otro idioma),
  las respuestas salen en ese idioma con su traducción al español; si es en español, salen en español con su traducción al inglés. Responde cualquier pregunta, la conversación esté o no relacionada. Los datos que solo tú
  conoces (precio, hora...) pueden aparecer entre corchetes, como [precio]. Se activa o desactiva con la casilla
  "Sugerir qué responder...". Son ideas generadas por una IA pequeña: revísalas y adáptalas antes de usarlas.
- Tarjetas por mensaje con la hora, quién habló y la traducción.

## Instalación
```
pip install -r requirements.txt
python transcriptor.py
```
O ejecuta `iniciar.bat`. Con `crear_acceso.ps1` creas un acceso directo en el Escritorio con el icono de Tole Tole.

Para el asistente IA instala [Ollama](https://ollama.com) (`winget install Ollama.Ollama`). El modelo (~2 GB)
se descarga solo la primera vez que hagas una pregunta.

## Notas
- Usa audífonos para evitar que se duplique el audio.
- Graba conversaciones solo con el consentimiento de los participantes, según la ley de tu país.
- Las respuestas de la IA pueden equivocarse, sobre todo en llamadas largas: verifica los datos importantes.

## Licencias
- El código de este proyecto es [MIT](LICENSE).
- Los modelos no se incluyen en el repositorio: se descargan en tu PC y tienen sus propias licencias
  (Whisper, Argos Translate y Qwen). En particular, `qwen2.5:3b` tiene una licencia de uso no comercial:
  si vas a usar el programa con fines comerciales, revisa su licencia o cambia `MODELO` en `transcriptor.py`
  por otro modelo de Ollama con licencia permisiva.
- La imagen del avatar (Tole Tole) no es de mi autoría; si tienes los derechos y quieres que se retire, avísame.
