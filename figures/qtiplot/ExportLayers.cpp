// QtiPlot 0.9.8.9 plugin. Export a transparent, point-sized vector layer from
// each live graph. Layout and typography are added separately at print size.
#include <QtCore/QDir>
#include <QtCore/QDebug>
#include <QtCore/QCoreApplication>
#include <QtCore/QFile>
#include <QtCore/QTextStream>
#include <QtCore/QTimer>
#include <QtGui/QPainter>
#include <QtGui/QApplication>
#include <QtGui/QMessageBox>
#include <QtGui/QPrinter>
#include <cmath>
#include <ImportExportPlugin.h>
#include <MultiLayer.h>
#include <Graph.h>
#include <Matrix.h>
#include <qwt_plot_curve.h>
#include <qwt_scale_map.h>
#include <qwt_symbol.h>

class PublicationLayers : public QObject, public ImportExportPlugin {
    Q_OBJECT
    Q_INTERFACES(ImportExportPlugin)
public:
    PublicationLayers() {
        if (!qgetenv("VPSC_QTI_PLAN").isEmpty())
            QTimer::singleShot(1800, this, SLOT(run()));
    }
private slots:
    void run() {
        QFile spec(QString::fromLocal8Bit(qgetenv("VPSC_QTI_PLAN")));
        if (!spec.open(QIODevice::ReadOnly)) { QCoreApplication::exit(2); return; }
        QTextStream input(&spec);
        while (!input.atEnd()) {
            const QStringList f = input.readLine().split('\t');
            if (f.size() != 14 || !render(f)) { QCoreApplication::exit(3); return; }
        }
        QCoreApplication::exit(0);
    }
private:
    bool render(const QStringList &f) {
        MultiLayer *window = qobject_cast<MultiLayer*>(applicationWindow()->window(f[0]));
        if (!window || !window->activeLayer()) {
            qWarning() << "Missing graph" << f[0];
            foreach (MdiSubWindow *w, applicationWindow()->windowsList()) qWarning() << w->objectName();
            QWidget *modal=QApplication::activeModalWidget();
            if (modal) { qWarning() << modal->windowTitle(); if (QMessageBox *m=qobject_cast<QMessageBox*>(modal)) qWarning() << m->text(); }
            return false;
        }
        Graph *graph = window->activeLayer();
        double wp=f[2].toDouble(), hp=f[3].toDouble();
        QPrinter pdf(QPrinter::HighResolution);
        pdf.setOutputFormat(QPrinter::PdfFormat);
        pdf.setOutputFileName(f[1]);
        pdf.setResolution(720);
        pdf.setFullPage(true);
        pdf.setPaperSize(QSizeF(wp, hp), QPrinter::Point);
        pdf.setDocName("QtiPlot " + f[0]);
        QPainter painter(&pdf);
        if (!painter.isActive()) return false;
        const int w=painter.window().width(), h=painter.window().height();
        const double scale=w/wp;
        QwtScaleMap xm, ym;
        if (f[8]=="log") ym.setTransformation(new QwtScaleTransformation(QwtScaleTransformation::Log10));
        xm.setScaleInterval(f[4].toDouble(),f[5].toDouble());
        ym.setScaleInterval(f[6].toDouble(),f[7].toDouble());
        xm.setPaintInterval(0,w); ym.setPaintInterval(h,0);
        painter.setRenderHint(QPainter::Antialiasing);
        painter.setClipRect(QRect(0,0,w,h));
        if (f[10] != "-") {
            Matrix *m=applicationWindow()->matrix(f[10]);
            if (!m) return false;
            QFile matrixTrace(f[1]+".matrix.tsv");
            if (!matrixTrace.open(QIODevice::WriteOnly)) return false;
            QTextStream matrixAudit(&matrixTrace);
            matrixAudit.setRealNumberNotation(QTextStream::ScientificNotation);
            matrixAudit.setRealNumberPrecision(16);
            const QStringList palette=f[13].split(",");
            double floor=f[11].toDouble(), ceil=f[12].toDouble();
            // Uniform physical bins. Project matrix contains the original density.
            for (int r=0; r<m->numRows(); ++r) for (int c=0; c<m->numCols(); ++c) {
                double val=m->cell(r,c);
                matrixAudit << r << '\t' << c << '\t' << val << '\n';
                if (val<=0) continue;
                double u=qBound(0., std::log(val/floor)/std::log(ceil/floor), 1.);
                int index=qMin(palette.size()-1,int(u*palette.size()));
                double x0=double(w)*c/m->numCols(), x1=double(w)*(c+1)/m->numCols();
                double y0=double(h)*(m->numRows()-r-1)/m->numRows(), y1=double(h)*(m->numRows()-r)/m->numRows();
                painter.fillRect(QRectF(x0,y0,x1-x0,y1-y0),QColor(palette[index]));
            }
        }
        QFile check(f[1]+".tsv");
        if (!check.open(QIODevice::WriteOnly)) return false;
        QTextStream audit(&check);
        audit.setRealNumberNotation(QTextStream::ScientificNotation); audit.setRealNumberPrecision(16);
        QStringList modes=f[9].split(',');
        int index=0;
        foreach (QwtPlotItem *item, graph->curvesList()) {
            QwtPlotCurve *c=dynamic_cast<QwtPlotCurve*>(item);
            if (!c) continue;
            if (index>=modes.size() || c->dataSize()==0) return false;
            for (int j=0; j<c->dataSize(); ++j)
                audit << index << '\t' << c->x(j) << '\t' << c->y(j) << '\n';
            if (modes[index]=="fill") {
                QPolygonF polygon;
                for (int j=0; j<c->dataSize(); ++j)
                    polygon << QPointF(xm.xTransform(c->x(j)), ym.xTransform(c->y(j)));
                painter.save(); painter.setPen(Qt::NoPen); painter.setBrush(c->brush());
                painter.drawPolygon(polygon); painter.restore();
            } else {
                QPen pen=c->pen(); pen.setCosmetic(false); pen.setWidthF(pen.widthF()*scale);
                pen.setCapStyle(Qt::RoundCap); pen.setJoinStyle(Qt::RoundJoin); c->setPen(pen);
                QwtSymbol sym=c->symbol(); QPen edge=sym.pen(); edge.setCosmetic(false);
                edge.setWidthF(edge.widthF()*scale); sym.setPen(edge);
                sym.setSize(qRound(sym.size().width()*scale)); c->setSymbol(sym);
                c->QwtPlotCurve::draw(&painter,xm,ym,0,c->dataSize()-1);
            }
            ++index;
        }
        painter.end();
        return index==modes.size();
    }
};
Q_EXPORT_PLUGIN2(PublicationLayersPlugin, PublicationLayers)
#include "export.moc"
