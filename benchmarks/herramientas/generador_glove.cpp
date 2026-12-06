#include <iostream>
#include <vector>
#include <string>
#include <cstdint>
#include <fstream>
#include <highfive/H5File.hpp>

using namespace std;

template <typename T>
void guardarArchivo(const string& ruta, vector<vector<T>>& data)
{
	uint32_t filas = data.size();
	uint32_t columnas = data[0].size();

	//Establecemos el lugar donde se generara el archivo y su formato .bin
	ofstream archivo(ruta, ios::binary);

	//Escibimos en la cabecera la cantidad de filas y columnas que tendra el dataset
	archivo.write(reinterpret_cast<char*>(&filas), sizeof(filas));
	archivo.write(reinterpret_cast<char*>(&columnas), sizeof(columnas));
	
	//Escribimos los puntos en el archivo
	for (vector<T>& punto : data)
		archivo.write(reinterpret_cast<char*>(punto.data()), columnas * sizeof(T));
	
	cout << "Generado: " << ruta << endl;
}


int main(int argc, char *argv[]) {

	//Obtenemos el archivo .hdf5
	HighFive::File archivo("datasets/originales/glove-200-angular.hdf5", HighFive::File::ReadOnly);
	
	//Guardamos los DataSet que ofrece
	auto train = archivo.getDataSet("train");
	auto test = archivo.getDataSet("test");
	auto neighbors = archivo.getDataSet("neighbors");
	auto dimensiones = train.getSpace().getDimensions();
	
	//Pasamos los datos a vectores de vectores de floats, que serviran como conjuntos de puntos
	vector<vector<float>> vectores;
	train.read(vectores);
	
	vector<vector<float>> consultas;
	test.read(consultas);
	
	vector<vector<uint32_t>> exactos;
	neighbors.read(exactos);
	
	cout << "Cantidad de vectores: " << vectores.size() << "  -   " << dimensiones[1] << " dimensiones" << endl;
	cout << "Cantidad de consultas:   " << consultas.size() << endl;
	
	guardarArchivo("datasets/bin/glove200_train.bin", vectores);
	guardarArchivo("datasets/bin/glove200_test.bin", consultas);
	guardarArchivo("datasets/bin/glove200_neighbors.bin", exactos);
	
	cout << "Archivos generados exitosamente" << endl;
	
	return 0;
}

