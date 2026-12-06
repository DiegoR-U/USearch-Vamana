#include <iostream>
#include <vector>
#include <chrono>
#include <utility>
#include <thread>
#include <string>
#include <hnsw/index_dense.hpp>
#include <hnsw/index_plugins.hpp>
#include "../herramientas/lector.hpp"

using namespace std;
using namespace unum::usearch;

int main(int argc, char *argv[]) {
	
	//Recuperamos los vectores del .bin
	vector<vector<float>> vectores = cargarArchivo<float>("datasets/bin/glove200_train.bin");
	vector<vector<float>> consultas = cargarArchivo<float>("datasets/bin/glove200_test.bin");
	vector<vector<uint32_t>> exactos = cargarArchivo<uint32_t>("datasets/bin/glove200_neighbors.bin");
	
	
	//Creamos el indice
	metric_punned_t metrica = metric_punned_t::builtin(200, metric_kind_t::cos_k, scalar_kind_t::f32_k);
	index_dense_config_t config(48, 128, 192);
	auto resultado = index_dense_t::make(metrica, config);
	
	if (!resultado)
	{
		cout << resultado.error.what() << endl;
		return 1;
	}
	
	index_dense_t index = std::move(resultado.index);
	
	
	//Calculamos el tiempo de construccion multithreading
	vector<thread> hilos;
	vector<string> errores(6);
	
	size_t n = vectores.size();
	vector<size_t> distancias = {0, n/6, n/3, n/2, (2 * n)/3, (5 * n)/6, n};
	
	auto inicio = chrono::steady_clock::now();
	
	if (!index.try_reserve(index_limits_t(n, 6)))
	{
		cout << "Error al reversar memoria" << endl;
		return 1;
	}
	
	for (size_t i  = 0; i < 6; i++)
	{
		hilos.emplace_back([&, i]()
		{
			size_t init = distancias[i];
			size_t fin = distancias[i+1];
			
			for (size_t j = init; j < fin; j++)
			{
				auto resultado = index.add(j, vectores[j].data(), i);
				
				if (!resultado)
				{
					errores[i] = resultado.error.what();
					break;
				}
			}
		});
	}

	for (thread& hilo : hilos)
		hilo.join();
	
	auto fin = chrono::steady_clock::now();
	
	for (size_t i = 0; i < 6; i++)
	{
		if (!errores[i].empty())
		{
			cout << errores[i] << endl;
			return 1;
		}
	}
	
	double tiempo_construction = chrono::duration<double>(fin - inicio).count();
	
	//Calculamos el tiempo de consultas
	size_t wanted = 75;
	size_t querys = 1000;
	
	
	vector<vector<uint32_t>> vecinos(querys);
	vector<double> tiempo(6, 0);	
	
	double tiempo_search = 0;
	
	hilos.clear();
	errores.assign(6, "");
	
	vector<size_t> distancias_search = {0, querys/6, querys/3, querys/2, (2 * querys)/3, (5 * querys)/6, querys};
	
	for (size_t i = 0; i < 6; i++)
	{
		hilos.emplace_back([&, i]()
		{
			size_t init = distancias_search[i];
			size_t fin = distancias_search[i+1];
			
			for (size_t j = init; j < fin; j++)
			{
				auto init_search = chrono::steady_clock::now();
				
				auto hnsw_busqueda = index.search(consultas[j].data(), wanted, i);
				
				auto end_search = chrono::steady_clock::now();
				
				tiempo[i] += chrono::duration<double>(end_search - init_search).count();
				
				if (!hnsw_busqueda)
				{
					errores[i] = hnsw_busqueda.error.what();
					break;
				}
				
				for (size_t k = 0; k < hnsw_busqueda.size(); k++)
					vecinos[j].push_back(hnsw_busqueda[k].member.key);
			}
		});
	}
	
	for (thread& hilo : hilos)
		hilo.join();
	
	for (size_t i = 0; i < 6; i++)
	{
		if (!errores[i].empty())
		{
			cout << errores[i] << endl;
			return 1;
		}
	}
	
	for (double time : tiempo)
		tiempo_search += time;
	
	double latencia_microseg = tiempo_search * 1000000.0 / querys;
	
	
	//Calculamos el recall
	size_t aciertos = 0;
	
	for (size_t i = 0; i < querys; i++)
	{
		for (uint32_t id : vecinos[i])
		{
			for (size_t j = 0; j < wanted; j++)
			{
				if (exactos[i][j] == id)
				{
					aciertos++;
					break;
				}
			}
		}
	}
	
	double recall = double(aciertos) / (querys * wanted);
	
	cout << "Nodos: " << index.size() << endl;
	cout << "T. Construccion: " << tiempo_construction << " segundos" << endl;
	cout << "T. Promedio - Consulta " << latencia_microseg << " microsegundos" << endl;
	cout << "Recall@" << wanted << ": " << recall << endl;
	cout << "Aciertos: " << aciertos << "/" << querys * wanted << endl;
	
	return 0;
}

