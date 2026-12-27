# PDF sandbox

The image in this directory is the only place where an uploaded PDF is opened.
The worker starts a new container for each step, without network, without
capabilities and with a read-only file system. It refuses a PDF with
JavaScript or other active content, attached files, encryption, or pages that
are too large, and renders the pages to images at 300 DPI. The text layer of a
PDF is never passed to the model.

Docker Compose builds the image (`unflatten-w-app-pdf-sandbox:1.1`) for you.
