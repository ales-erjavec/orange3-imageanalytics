import logging
from types import SimpleNamespace
from typing import Optional

from AnyQt.QtCore import Qt
from AnyQt.QtWidgets import QPushButton, QFormLayout, QStyle, QWidget

from Orange.data import Table, Variable
from Orange.misc.utils.embedder_utils import EmbeddingConnectionError
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.concurrent import ConcurrentWidgetMixin, TaskState
from Orange.widgets.utils.itemmodels import VariableListModel
from Orange.widgets.widget import Input, Msg, Output, OWWidget
from orangecontrib.imageanalytics.image_embedder import \
    MODELS as EMBEDDERS_INFO
from orangecontrib.imageanalytics.image_embedder import ImageEmbedder
from orangecontrib.imageanalytics.utils.image_utils import filter_image_attributes
from orangecontrib.imageanalytics.widgets.utils.modelcardlist import (
    Model, ModelCardList,
)

log = logging.getLogger(__name__)


class EmbedderModel(Model):
    """Model adapter for the image embedding task."""

    def __init__(self, key, info):
        super().__init__(key)
        self.name = info["name"]
        self.year = info.get("year")
        self.size = info.get("size")
        self.use = info.get("use", "")
        model_cls = info.get("model")
        self._model_cls = model_cls
        self.is_local = bool(info.get("is_local")) and model_cls is not None
        self.can_download = (
            self.is_local and hasattr(model_cls, "download_from_hf"))
        self.can_delete = self.can_download

    def is_downloaded(self):
        return not self.is_local or self._model_cls.is_cached()

    def download(self, progress_callback=None):
        self._model_cls.download_from_hf(
            progress_callback=progress_callback)

    def remove(self):
        self._model_cls.remove_cached()


class Result(SimpleNamespace):
    embedding: Optional[Table] = None
    skip_images: Optional[Table] = None
    num_skipped: Optional[int] = None


def run_embedding(
    images: Table,
    file_paths_attr: Variable,
    embedder_name: str,
    state: TaskState,
) -> Result:
    """
    Run the embedding process

    Parameters
    ----------
    images
        Data table with images to embed.
    file_paths_attr
        The column of the table with images.
    embedder_name
        The name of the current embedder.
    state
        State object used for controlling and progress.

    Returns
    -------
    The object that holds embedded images, skipped images, and number
    of skipped images.
    """

    # model download is handled by the card; cached before embedding starts
    embedder = ImageEmbedder(model=embedder_name)

    def callback(s):
        if state.is_interruption_requested():
            raise InterruptedError("embedding interrupted")
        state.set_progress_value(s * 100)

    try:
        emb, skip, n_skip = embedder(images, col=file_paths_attr, callback=callback)
    except EmbeddingConnectionError:
        state.set_partial_result("squeezenet")
        embedder = ImageEmbedder(model="squeezenet")
        emb, skip, n_skip = embedder(images, col=file_paths_attr, callback=callback)

    return Result(embedding=emb, skip_images=skip, num_skipped=n_skip)


class OWImageEmbedding(OWWidget, ConcurrentWidgetMixin):
    name = "Image Embedding"
    description = "Image embedding through deep neural networks."
    keywords = "image embedding, embedding, image"
    icon = "icons/ImageEmbedding-symbolic.svg"
    priority = 150

    want_main_area = False
    buttons_area_orientation = Qt.Vertical
    resizing_enabled = False
    _auto_apply = Setting(default=True)

    class Inputs:
        images = Input("Images", Table)

    class Outputs:
        embeddings = Output("Embeddings", Table, default=True)
        skipped_images = Output("Skipped Images", Table)

    class Warning(OWWidget.Warning):
        switched_local_embedder = Msg(
            "No internet connection: switched to local embedder"
        )
        no_image_attribute = Msg(
            "Please provide data with an image attribute."
        )
        images_skipped = Msg("{} images are skipped.")

    class Error(OWWidget.Error):
        unexpected_error = Msg("Embedding error: {}")

    settings_version = 2
    cb_image_attr_current_id = Setting(default=0)

    current_embedder: str = Setting("inceptionnext_atto-local")
    _previous_attr_id = None

    _NO_DATA_INFO_TEXT = "No data on input."

    def __init__(self):
        OWWidget.__init__(self)
        ConcurrentWidgetMixin.__init__(self)

        self.embedders = sorted(
            list(EMBEDDERS_INFO), key=lambda k: EMBEDDERS_INFO[k]["order"]
        )
        self._image_attributes = None
        self._input_data = None
        self._task = None
        self._setup_layout()

    def _setup_layout(self):
        form = QFormLayout(
            spacing=8,
            labelAlignment=Qt.AlignLeft,
            formAlignment=Qt.AlignLeft,
            fieldGrowthPolicy=QFormLayout.ExpandingFieldsGrow,
        )
        gui.widgetBox(self.controlArea, "Settings", orientation=form)

        self.cb_image_attr = gui.comboBox(
            widget=None,
            master=self,
            value="cb_image_attr_current_id",
            label="Image attribute:",
            orientation=Qt.Horizontal,
            callback=self._cb_image_attr_changed,
        )
        self.embedder_models = {
            key: EmbedderModel(key, EMBEDDERS_INFO[key])
            for key in self.embedders
        }
        self.embedder_cards = ModelCardList()
        for key in self.embedders:
            card = self.embedder_cards.add_model(self.embedder_models[key])
            card.downloadFinished.connect(self._card_download_finished)
        self.embedder_cards.setMinimumSize(400, 280)
        self.embedder_cards.activated.connect(self._embedder_activated)

        # fall back to the first embedder if the stored one is not available
        key = (
            self.current_embedder
            if self.current_embedder in EMBEDDERS_INFO
            else self.embedders[0]
        )
        self.current_embedder = key
        self.embedder_info = gui.widgetLabel(
            None, EMBEDDERS_INFO[key]["description"]
        )
        self.embedder_cards.set_active_index(self.embedders.index(key))
        form.addRow("Image attribute:", self.cb_image_attr)
        # the cards are added as a spanning row under the "Embedder:" label
        form.addRow("Embedder:", QWidget())
        form.setWidget(2, QFormLayout.ItemRole.SpanningRole, self.embedder_cards)
        form.setWidget(3, QFormLayout.ItemRole.SpanningRole, self.embedder_info)

        self.auto_commit_widget = gui.auto_commit(
            widget=self.buttonsArea,
            master=self,
            value="_auto_apply",
            label="Apply",
        )

        self.cancel_button = QPushButton(
            "Cancel",
            icon=self.style().standardIcon(QStyle.SP_DialogCancelButton),
        )
        self.cancel_button.clicked.connect(self.cancel)
        self.buttonsArea.layout().addWidget(self.cancel_button)
        self.cancel_button.setDisabled(True)

    @Inputs.images
    def set_data(self, data):
        self.Warning.clear()
        self.cancel()
        self.clear_outputs()

        if not data:
            self._input_data = None
            return

        self._image_attributes = filter_image_attributes(data)
        if not self.cb_image_attr_current_id < len(self._image_attributes):
            self.cb_image_attr_current_id = 0

        self.cb_image_attr.setModel(VariableListModel(self._image_attributes))
        self.cb_image_attr.setCurrentIndex(self.cb_image_attr_current_id)

        if not self._image_attributes:
            self._input_data = None
            self.Warning.no_image_attribute()
            self.clear_outputs()
            return

        self._input_data = data
        self._previous_attr_id = self.cb_image_attr_current_id
        self.commit.now()

    def _cb_image_attr_changed(self):
        if self._previous_attr_id != self.cb_image_attr_current_id:
            # recompute embeddings only when selected value in dropdown changes
            self._previous_attr_id = self.cb_image_attr_current_id
            self.cancel()
            self.commit.deferred()

    def _embedder_activated(self, index: int):
        self.set_current_embedder(self.embedder_cards.card_at(index).key())

    def _card_download_finished(self, success: bool, error: str):
        """Resume an embedding that waited for the model download."""
        if self._input_data is not None:
            self.commit.deferred()

    def set_current_embedder(self, key):
        """Set the current embedder

        `key` must key into EMBEDDERS_INFO
        """
        assert key in EMBEDDERS_INFO
        if self.current_embedder != key:
            self.current_embedder = key
            self.embedder_cards.set_active_index(self.embedders.index(key))
            self.embedder_info.setText(
                EMBEDDERS_INFO[key]["description"]
            )
            self.cancel()
            self.commit.deferred()
            self.Warning.switched_local_embedder.clear()

    @gui.deferred
    def commit(self):
        if not self._image_attributes or self._input_data is None:
            self.clear_outputs()
            return
        card = self.embedder_cards.active_card()
        if card is not None and card.is_downloading():
            # the model is being downloaded; the card reports the
            # progress and the embedding starts when it finishes
            return

        self.cancel_button.setDisabled(False)

        embedder_name = self.current_embedder
        image_attribute = self._image_attributes[self.cb_image_attr_current_id]
        self.start(
            run_embedding, self._input_data, image_attribute, embedder_name
        )
        self.Error.unexpected_error.clear()

    def on_done(self, result: Result) -> None:
        """
        Invoked when task is done.

        Parameters
        ----------
        result
            Embedding results.
        """
        self.cancel_button.setDisabled(True)
        assert len(self._input_data) == len(result.embedding or []) + len(
            result.skip_images or []
        )
        self._send_output_signals(result)
        # the model may have been downloaded during the embedding
        self.embedder_cards.refresh_statuses()

    def on_partial_result(self, result: str) -> None:
        self._switch_to_local_embedder()

    def on_exception(self, ex: Exception) -> None:
        """
        When an exception occurs during the calculation.

        Parameters
        ----------
        ex
            Exception occurred during the embedding.
        """
        log.debug(ex, exc_info=ex)
        self.cancel_button.setDisabled(True)
        if isinstance(ex, InterruptedError):
            # the user cancelled the task; this is not an error
            self.Error.unexpected_error.clear()
            return
        self.Error.unexpected_error(str(ex), exc_info=ex)
        self.clear_outputs()

    def cancel(self):
        self.cancel_button.setDisabled(True)
        super().cancel()

    def _switch_to_local_embedder(self):
        self.Warning.switched_local_embedder()
        self.set_current_embedder("squeezenet")

    def _send_output_signals(self, result: Result) -> None:
        self.Warning.images_skipped.clear()
        self.Outputs.embeddings.send(result.embedding)
        self.Outputs.skipped_images.send(result.skip_images)
        if result.num_skipped != 0:
            self.Warning.images_skipped(result.num_skipped)

    def clear_outputs(self):
        self._send_output_signals(
            Result(embedding=None, skip_images=None, num_skipped=0)
        )

    def onDeleteWidget(self):
        self.cancel()
        self.embedder_cards.shutdown()
        super().onDeleteWidget()

    @classmethod
    def migrate_settings(cls, settings, version):
        if version is None or version < 2:
            cb_embedder_current_id = settings.pop("cb_embedder_current_id", 0)
            current_embedder = [
                "inception-v3",
                "squeezenet",
                "vgg16",
                "vgg19",
                "painters",
                "deeploc",
                "openface",
            ][cb_embedder_current_id]
            settings["current_embedder"] = current_embedder


if __name__ == "__main__":
    from orangewidget.utils.widgetpreview import WidgetPreview

    WidgetPreview(OWImageEmbedding).run(
        Table("https://datasets.biolab.si/core/bone-healing.xlsx")
    )
